"""Integration tests for the drift monitor (build-plan Day 22).

Marked ``integration``: needs Postgres (features + drift_reports) and a Production model
(for the frozen reference and the forecast-drift comparison). Verifies the done-when:
a report is generated and the verdict is written to ``drift_reports`` -- idempotently.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.models.registry import get_production_info
from volatility_mlops.monitoring.drift import generate_drift_report

pytestmark = pytest.mark.integration

VALID_VERDICTS = {"ok", "warning", "alert", "insufficient_data"}


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture
def _require_model():
    if not get_production_info():
        pytest.skip("no Production model registered; run `make register` first")


def _count(engine, report_date) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT count(*) FROM drift_reports WHERE report_date = :d"),
            {"d": report_date},
        ).scalar_one()


def test_generates_a_report_and_writes_the_verdict(engine, _require_model):
    summary = generate_drift_report(engine)
    report_date = summary["report_date"]

    assert summary["verdict"] in VALID_VERDICTS
    assert _count(engine, report_date) == 1  # a row landed for this date

    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT overall_verdict, drift_stats, reference_start, current_end "
                "FROM drift_reports WHERE report_date = :d"
            ),
            {"d": report_date},
        ).one()
    assert row.overall_verdict in VALID_VERDICTS
    assert "n_reference" in row.drift_stats and "n_current" in row.drift_stats
    assert row.reference_start is not None
    assert row.current_end is not None


def test_rerun_is_idempotent(engine, _require_model):
    first = generate_drift_report(engine)
    report_date = first["report_date"]
    before = _count(engine, report_date)
    generate_drift_report(engine)  # same date, same reference
    after = _count(engine, report_date)
    assert before == 1
    assert after == 1  # upsert overwrote the day's row, did not append


def test_scored_report_exposes_feature_psi(engine, _require_model):
    summary = generate_drift_report(engine)
    if summary["verdict"] == "insufficient_data":
        pytest.skip("current window below min_observations in this environment")
    # A scored run reports PSI for every feature and a prediction-drift number.
    assert "per_feature_psi" in summary
    assert "prediction_psi" in summary
    assert 0.0 <= summary["share_drifting"] <= 1.0
