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


# ---- the accuracy path against the real tables (dates inside the calendar, no real rows)
from volatility_mlops.models.registry import get_production_info  # noqa: E402
from volatility_mlops.monitoring import alerts as alerts_module  # noqa: E402
from volatility_mlops.trading_calendar import add_trading_days  # noqa: E402

D0 = date(2011, 6, 15)  # well before any stored metric, report or alert


@pytest.fixture()
def series(engine):
    """Seven live points for the Production version ending D0: 1.0x, then 1.5x the baseline.

    Plus decoys that must be ignored: the same version's backfill series and another
    version's live series, both terrible.
    """
    info = get_production_info()
    if not info or alerts_module.model_validation_mae(info) is None:
        pytest.skip("needs a Production model with a validation_mae tag")
    base = alerts_module.model_validation_mae(info)
    days = [add_trading_days(D0, -i) for i in range(6, -1, -1)]
    insert = text(
        """INSERT INTO performance_metrics (metric_date, model_name, model_version, source,
        window_days, window_start, n_outcomes, mae, rmse, qlike, mz_slope, mz_r2)
        VALUES (:d, :m, :v, :src, 63, :d, 1800, :mae, 0.1, 0.3, 1.0, 0.4)"""
    )
    rows = []
    for d, r in zip(days, [1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.5], strict=True):
        rows.append(
            {"d": d, "m": info["name"], "v": str(info["version"]), "src": "live", "mae": base * r}
        )
        rows.append(
            {"d": d, "m": info["name"], "v": str(info["version"]), "src": "backfill", "mae": base}
        )
        rows.append({"d": d, "m": info["name"], "v": "9999", "src": "live", "mae": base * 9})
    with engine.begin() as conn:
        conn.execute(insert, rows)
    yield info, days
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM performance_metrics WHERE metric_date <= :d"), {"d": D0})
        conn.execute(text("DELETE FROM alerts WHERE alert_date <= :d"), {"d": D0})


def _perf(engine, day):
    return [a for a in evaluate_alerts(engine, day)["alerts"] if a.signal == "performance"]


def test_accuracy_alert_from_the_live_series_only(engine, series) -> None:
    """21 sessions after D0 all seven points exist: 5 at 1.5x -> alert (decoys ignored)."""
    _, days = series
    (a,) = _perf(engine, add_trading_days(D0, 21))
    assert a.severity == "alert" and a.observed == pytest.approx(1.5)


def test_a_past_date_sees_only_points_that_existed_then(engine, series) -> None:
    """On D0 itself no point is scored yet (each needs 21 more sessions): nothing to judge.

    Two sessions after the 4th point matured, only 4 points existed -> a warning, not
    the alert that later outcomes would justify.
    """
    _, days = series
    summary = evaluate_alerts(engine, D0)
    assert "not yet measurable" in summary["accuracy_status"]
    (a,) = _perf(engine, add_trading_days(days[3], 21))
    assert a.severity == "warning"  # points 1.0, 1.0, 1.5, 1.5 only


def test_judges_the_version_that_was_live_on_the_date(engine, series, monkeypatch) -> None:
    """After a promotion, re-evaluating a date still judges the version its report used."""
    info, _ = series
    day = add_trading_days(D0, 21)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO drift_reports (report_date, current_end, drift_stats, "
                "overall_verdict) VALUES (:d, :d, CAST(:s AS jsonb), 'ok')"
            ),
            {"d": day, "s": f'{{"assessed_verdict": "ok", "model_version": "{info["version"]}"}}'},
        )
    try:
        promoted = {**info, "version": "9999", "tags": {}}  # pretend v9999 is Production now
        monkeypatch.setattr(alerts_module, "get_production_info", lambda: promoted)
        (a,) = _perf(engine, day)
        assert a.subject == f"{info['name']} v{info['version']}" and a.severity == "alert"
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM drift_reports WHERE report_date = :d"), {"d": day})
