"""Integration tests for the Prefect monitoring flow (Day 24).

Marked ``integration``: needs Postgres and a Production model. Runs the real flow under an
ephemeral Prefect backend. The conftest restores every table written here.
"""

from __future__ import annotations

from datetime import date

import pytest
from prefect.testing.utilities import prefect_test_harness
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.flows import monitoring
from volatility_mlops.models.registry import get_production_info
from volatility_mlops.monitoring.drift import ARTIFACT_DIR

pytestmark = pytest.mark.integration

AS_OF = date(2026, 9, 9)  # the last feature date of the frozen dev data


@pytest.fixture(scope="module", autouse=True)
def _harness():
    with prefect_test_harness():
        yield


@pytest.fixture(autouse=True)
def _require_model_and_restore_html():
    if not get_production_info():
        pytest.skip("no Production model registered; run `make register` first")
    html = ARTIFACT_DIR / f"drift_{AS_OF.isoformat()}.html"
    saved = html.read_bytes() if html.exists() else None
    yield
    if saved is None:
        html.unlink(missing_ok=True)
    else:
        html.write_bytes(saved)


def _snapshot(engine) -> dict[str, list]:
    out = {}
    with engine.connect() as conn:
        for table, cols in {
            "drift_reports": "report_date, drift_stats::text, overall_verdict",
            "alerts": "alert_date, signal, subject, severity, message, updated_at",
            "performance_metrics": "metric_date, model_version, source, mae",
            "prediction_outcomes": "prediction_id, realized_vol, predicted_vol",
        }.items():
            out[table] = conn.execute(text(f"SELECT {cols} FROM {table} ORDER BY 1, 2")).all()
    return out


def test_runs_all_steps_and_a_rerun_changes_nothing():
    engine = get_engine()
    summary = monitoring.daily_monitoring(AS_OF)
    assert summary["drift_verdict"] in ("ok", "warning", "alert")  # fresh data: assessed
    assert summary["accuracy_status"]
    first = _snapshot(engine)
    monitoring.daily_monitoring(AS_OF)
    assert _snapshot(engine) == first  # idempotent end to end (rule 5)


def test_a_failed_step_writes_a_flow_failure_alert(monkeypatch):
    engine = get_engine()

    def _boom(as_of_date):
        raise RuntimeError("injected drift failure")

    monkeypatch.setattr(monitoring, "drift_step", _boom)
    with pytest.raises(RuntimeError, match="injected"):
        monitoring.daily_monitoring(AS_OF)
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT severity, message FROM alerts WHERE alert_date = :d "
                "AND signal = 'flow_failure' AND subject = 'daily-monitoring'"
            ),
            {"d": AS_OF},
        ).one()
    assert row.severity == "alert" and "injected drift failure" in row.message
