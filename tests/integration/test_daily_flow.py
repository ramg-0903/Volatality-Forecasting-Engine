"""Integration tests for the Prefect daily flow (build-plan Day 19 done-when).

Marked ``integration``: needs Postgres and a Production model. Ingestion is monkeypatched
to no-ops so no test touches a live data provider (project rule). Runs the real flow under
an ephemeral Prefect backend (``prefect_test_harness``). The key guarantee is that a
quality-gate failure halts the flow *before* any prediction is written.
"""

from __future__ import annotations

from datetime import date

import pytest
from prefect.testing.utilities import prefect_test_harness
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.flows import daily
from volatility_mlops.models.registry import get_production_info
from volatility_mlops.monitoring.drift import ARTIFACT_DIR
from volatility_mlops.quality.runner import QualityGateError

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module", autouse=True)
def _harness():
    with prefect_test_harness():
        yield


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture
def _require_model():
    if not get_production_info():
        pytest.skip("no Production model registered; run `make register` first")


@pytest.fixture(autouse=True)
def _no_new_drift_html():
    """The monitoring step renders an HTML drift report; remove any the test created."""
    before = set(ARTIFACT_DIR.glob("*.html"))
    yield
    for path in set(ARTIFACT_DIR.glob("*.html")) - before:
        path.unlink()


def _alerts_today(engine) -> list[tuple[str, str, str]]:
    with engine.connect() as conn:
        return [
            tuple(r)
            for r in conn.execute(
                text(
                    "SELECT signal, subject, severity FROM alerts WHERE alert_date = :d "
                    "ORDER BY signal, subject"
                ),
                {"d": date.today()},
            )
        ]


def _prediction_count(engine) -> int:
    with engine.connect() as conn:
        return conn.execute(text("SELECT count(*) FROM predictions")).scalar_one()


def _stub_ingestion(monkeypatch):
    # No network: ingestion becomes a no-op (the DB already holds history).
    monkeypatch.setattr(daily, "ingest_prices", lambda start, end: 0)
    monkeypatch.setattr(daily, "ingest_macro_series", lambda start, end: 0)


def test_quality_failure_halts_before_predictions(engine, monkeypatch):
    _stub_ingestion(monkeypatch)

    def _boom(start, end, run_date):
        raise QualityGateError("injected failure")

    monkeypatch.setattr(daily, "quality_gate", _boom)
    # also stub the downstream steps so, if the gate somehow didn't halt, we'd notice
    monkeypatch.setattr(daily, "rebuild_features", lambda: pytest.fail("ran after gate failure"))

    before = _prediction_count(engine)
    with pytest.raises(QualityGateError):
        daily.daily_inference()
    assert _prediction_count(engine) == before  # nothing written past the gate
    # The failure hook recorded it as an alert.
    assert ("flow_failure", "daily-inference", "alert") in _alerts_today(engine)


def test_happy_path_writes_predictions(engine, monkeypatch, _require_model):
    _stub_ingestion(monkeypatch)
    # Stub the quality gate too: it is clock-sensitive (staleness compares the frozen
    # dev data against the real "today") and is covered on its own in test_quality_runner.
    # This test verifies the flow WIRING -> features rebuild + predictions written.
    monkeypatch.setattr(daily, "quality_gate", lambda start, end, run_date: None)
    n = daily.daily_inference()
    assert n > 0
    # The monitoring subflow ran: today's drift report exists and the alert rules ran
    # (on frozen dev data the monitor is blind today -> a drift_blind warning).
    with engine.connect() as conn:
        verdict = conn.execute(
            text("SELECT overall_verdict FROM drift_reports WHERE report_date = :d"),
            {"d": date.today()},
        ).scalar_one()
    assert verdict == "stale"
    signals = [a[0] for a in _alerts_today(engine)]
    assert "drift_blind" in signals
    # (a flow_failure row from an earlier failed run today is kept: it is history)
    assert set(signals) <= {"drift_blind", "flow_failure"}


def test_monitoring_failure_fails_the_daily_run_and_records_both(
    engine, monkeypatch, _require_model
):
    """A failed monitoring subflow fails daily-inference; each flow writes its own row."""
    from volatility_mlops.flows import monitoring

    _stub_ingestion(monkeypatch)
    monkeypatch.setattr(daily, "quality_gate", lambda start, end, run_date: None)

    def _boom(as_of_date):
        raise RuntimeError("injected monitoring failure")

    monkeypatch.setattr(monitoring, "drift_step", _boom)
    with pytest.raises(RuntimeError, match="injected monitoring failure"):
        daily.daily_inference()
    failures = {(s, sev) for sig, s, sev in _alerts_today(engine) if sig == "flow_failure"}
    assert {("daily-monitoring", "alert"), ("daily-inference", "alert")} <= failures
