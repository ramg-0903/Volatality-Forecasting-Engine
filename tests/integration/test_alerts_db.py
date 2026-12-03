"""Integration tests for the alerts table (Day 24): idempotent writes and pruning.

Marked ``integration``: needs Postgres with migration 0010. The suite's conftest restores
the ``alerts`` table afterwards.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.monitoring.alerts import (
    Alert,
    evaluate_alerts,
    record_flow_failure,
    write_alerts,
)

pytestmark = pytest.mark.integration

DAY = date(2001, 1, 2)  # far outside the data: no real alert lives here


DAY_BEFORE = DAY - timedelta(days=1)


def _clean(eng) -> None:
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM alerts WHERE alert_date <= :d"), {"d": DAY})
        conn.execute(text("DELETE FROM drift_reports WHERE report_date <= :d"), {"d": DAY})


@pytest.fixture()
def engine():
    eng = get_engine()
    _clean(eng)
    yield eng
    _clean(eng)


def _rows(engine):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT signal, subject, severity, observed, message, details, updated_at "
                "FROM alerts WHERE alert_date = :d ORDER BY signal, subject"
            ),
            {"d": DAY},
        ).all()


PERF = Alert(
    "performance",
    "m v1",
    "warning",
    "worse",
    observed=1.25,
    threshold=1.2,
    details={"baseline_mae": 0.07},
)
DRIFT = Alert("drift", "m v1", "warning", "drifting", observed=1.0, threshold=3.0)


def test_rewrite_identical_is_a_no_op(engine) -> None:
    write_alerts(engine, DAY, [PERF, DRIFT])
    first = _rows(engine)
    assert [r.signal for r in first] == ["drift", "performance"]
    write_alerts(engine, DAY, [PERF, DRIFT])
    assert _rows(engine) == first  # updated_at untouched too


def test_changed_alert_is_updated_in_place(engine) -> None:
    write_alerts(engine, DAY, [PERF])
    (before,) = _rows(engine)
    escalated = Alert("performance", "m v1", "alert", "much worse", observed=1.5, threshold=1.4)
    write_alerts(engine, DAY, [escalated])
    (after,) = _rows(engine)
    assert after.severity == "alert" and after.observed == 1.5
    assert after.updated_at > before.updated_at


def test_alerts_that_no_longer_hold_are_deleted_but_flow_failures_kept(engine) -> None:
    write_alerts(engine, DAY, [PERF, DRIFT])
    record_flow_failure(engine, "daily_inference", DAY, "boom")
    write_alerts(engine, DAY, [DRIFT])
    assert [r.signal for r in _rows(engine)] == ["drift", "flow_failure"]
    write_alerts(engine, DAY, [])
    assert [r.signal for r in _rows(engine)] == ["flow_failure"]


def test_flow_failure_rerecorded_is_idempotent(engine) -> None:
    record_flow_failure(engine, "daily_inference", DAY, "boom")
    first = _rows(engine)
    record_flow_failure(engine, "daily_inference", DAY, "boom")
    assert _rows(engine) == first


def test_evaluate_twice_leaves_table_unchanged(engine) -> None:
    """End to end on the real tables: a re-run of the same date changes nothing."""
    summary = evaluate_alerts(engine, DAY)
    first = _rows(engine)
    evaluate_alerts(engine, DAY)
    assert _rows(engine) == first
    assert summary["accuracy_status"]


def test_drift_judged_only_on_the_dates_own_report(engine) -> None:
    """A halted run has no report today: yesterday's drift is not re-filed under today."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO drift_reports (report_date, current_end, drift_stats, "
                "overall_verdict) VALUES (:d, :d, CAST(:s AS jsonb), 'alert')"
            ),
            {"d": DAY_BEFORE, "s": '{"assessed_verdict": "alert"}'},
        )
    evaluate_alerts(engine, DAY)
    assert [r.signal for r in _rows(engine)] == []
    evaluate_alerts(engine, DAY_BEFORE)
    with engine.connect() as conn:
        signals = (
            conn.execute(text("SELECT signal FROM alerts WHERE alert_date = :d"), {"d": DAY_BEFORE})
            .scalars()
            .all()
        )
    assert signals == ["drift"]
