"""Integration test for the quality runner against the real Postgres stack.

Marked ``integration``. Runs the gate over the real (clean) data, confirms every
result is persisted, and that no error-severity check fails. Uses a sentinel
``run_date`` so the persisted rows can be cleaned up.
"""

from datetime import date

import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.quality.base import Severity
from volatility_mlops.quality.checks import _log_returns
from volatility_mlops.quality.runner import _load_window, run_quality_checks

pytestmark = pytest.mark.integration

SENTINEL = date(1990, 1, 1)  # marker run_date so test rows are easy to remove


@pytest.fixture
def engine():
    return get_engine()


@pytest.fixture(autouse=True)
def _clean_results(engine):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM data_quality_results WHERE run_date = :d"), {"d": SENTINEL})
    yield
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM data_quality_results WHERE run_date = :d"), {"d": SENTINEL})


def test_run_persists_results_and_real_data_passes_error_gates(engine):
    results = run_quality_checks(engine, run_date=SENTINEL, raise_on_error=False)

    assert len(results) == 8

    with engine.connect() as conn:
        persisted = conn.execute(
            text("SELECT count(*) FROM data_quality_results WHERE run_date = :d"),
            {"d": SENTINEL},
        ).scalar_one()
    assert persisted == 8

    # Real data must clear every ERROR-severity gate (warn-level flags are allowed).
    errors = [r for r in results if r.severity is Severity.ERROR and not r.passed]
    assert errors == [], f"unexpected error-severity failures: {errors}"


def test_a_window_includes_the_session_before_it(engine):
    # The return INTO the window's first day must be checked: after an incremental
    # re-ingest, a seam with the older stored rows (e.g. an unhandled split) lies there.
    with engine.connect() as conn:
        latest = conn.execute(text("SELECT max(trade_date) FROM raw_ohlcv")).scalar_one()
        previous = conn.execute(
            text("SELECT max(trade_date) FROM raw_ohlcv WHERE trade_date < :d"), {"d": latest}
        ).scalar_one()
    window = _load_window(engine, start=latest, end=latest)
    assert sorted(set(window["trade_date"])) == [previous, latest]
    # ...so a one-day window still yields one return per ticker, not none.
    assert _log_returns(window).notna().sum() == window["ticker"].nunique()


def test_staleness_is_judged_as_of_the_run_date(engine):
    """A replayed date is not stale just because the replay runs later (Day 24 demo)."""
    with engine.connect() as conn:
        latest = conn.execute(text("SELECT max(trade_date) FROM raw_ohlcv")).scalar_one()
        max_id = conn.execute(
            text("SELECT coalesce(max(id), 0) FROM data_quality_results")
        ).scalar_one()
    try:
        fresh = run_quality_checks(
            engine, start=latest, end=latest, run_date=latest, raise_on_error=False
        )
        late = run_quality_checks(
            engine,
            start=latest,
            end=latest,
            run_date=date.fromordinal(latest.toordinal() + 30),
            raise_on_error=False,
        )
    finally:
        with engine.begin() as conn:  # remove exactly the rows this test wrote
            conn.execute(text("DELETE FROM data_quality_results WHERE id > :i"), {"i": max_id})
    (s_fresh,) = [r for r in fresh if r.check_name == "staleness"]
    (s_late,) = [r for r in late if r.check_name == "staleness"]
    assert s_fresh.passed and s_fresh.observed_value == 0
    assert not s_late.passed and s_late.observed_value == 30
