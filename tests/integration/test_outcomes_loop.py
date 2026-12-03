"""Integration tests for the delayed-label loop (build-plan section 10.3 / Day 23).

Marked ``integration``: needs Postgres (features, predictions, outcomes) and a Production
model. Verifies the done-when: matured predictions join to outcomes and the rolling error
series is populated -- and that every step is idempotent and never scores early.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.models.registry import get_production_info, load_production_model
from volatility_mlops.monitoring.backfill import backfill_predictions
from volatility_mlops.monitoring.performance import (
    load_performance_config,
    update_performance_metrics,
)
from volatility_mlops.monitoring.resolve import resolve_outcomes

pytestmark = pytest.mark.integration

# Enough labelled dates for at least one full 63-day rolling window.
BACKFILL_DAYS = 90


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture(scope="module")
def backfilled(engine):
    info = get_production_info()
    if not info:
        pytest.skip("no Production model registered; run `make register` first")
    n = backfill_predictions(
        engine, load_production_model(), info, n_days=BACKFILL_DAYS, horizon_days=21
    )
    assert n > 0
    return info


def _all(engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).all()


def _scalar(engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).scalar_one()


def test_backfill_rows_are_marked_and_rerun_is_idempotent(engine, backfilled):
    before = _scalar(engine, "SELECT count(*) FROM predictions WHERE source = 'backfill'")
    backfill_predictions(
        engine, load_production_model(), backfilled, n_days=BACKFILL_DAYS, horizon_days=21
    )
    after = _scalar(engine, "SELECT count(*) FROM predictions WHERE source = 'backfill'")
    assert before == after > 0


def test_nothing_resolves_before_its_answer_exists(engine, backfilled):
    # Take one backfilled prediction, clear its outcome, and resolve "as of" the day
    # before its answer became observable: it must not be scored.
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                SELECT p.prediction_id,
                       greatest(p.resolves_on, f.target_available_on) AS observable_on
                FROM predictions p
                JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
                WHERE p.source = 'backfill' AND f.target_fwd_rv_21 IS NOT NULL
                ORDER BY p.as_of_date DESC LIMIT 1
                """
            )
        ).one()
        conn.execute(
            text("DELETE FROM prediction_outcomes WHERE prediction_id = :id"),
            {"id": row.prediction_id},
        )

    def resolved() -> int:
        return _scalar(
            engine,
            "SELECT count(*) FROM prediction_outcomes WHERE prediction_id = :id",
            id=row.prediction_id,
        )

    resolve_outcomes(engine, as_of_date=row.observable_on - timedelta(days=1))
    assert resolved() == 0  # one day early: the outcome is not knowable yet
    resolve_outcomes(engine, as_of_date=row.observable_on)
    assert resolved() == 1  # on the day it becomes observable, it is scored


def test_matured_predictions_resolve_against_the_stored_label(engine, backfilled):
    resolve_outcomes(engine)
    unresolved = _scalar(
        engine,
        """
        SELECT count(*) FROM predictions p
        JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
        LEFT JOIN prediction_outcomes o ON o.prediction_id = p.prediction_id
        WHERE p.source = 'backfill' AND f.target_fwd_rv_21 IS NOT NULL
          AND o.prediction_id IS NULL
        """,
    )
    assert unresolved == 0
    mismatches = _scalar(
        engine,
        """
        SELECT count(*) FROM prediction_outcomes o
        JOIN predictions p ON p.prediction_id = o.prediction_id
        JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
        WHERE abs(o.realized_vol - f.target_fwd_rv_21) > 1e-12
           OR abs(o.abs_error - abs(o.realized_vol - p.predicted_vol)) > 1e-12
        """,
    )
    assert mismatches == 0  # truth is the training label; errors match their definition


def test_unmatured_live_predictions_stay_unresolved(engine, backfilled):
    resolve_outcomes(engine)
    scored_unlabelled = _scalar(
        engine,
        """
        SELECT count(*) FROM prediction_outcomes o
        JOIN predictions p ON p.prediction_id = o.prediction_id
        JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
        WHERE f.target_fwd_rv_21 IS NULL
        """,
    )
    assert scored_unlabelled == 0


def test_resolve_rerun_is_idempotent(engine, backfilled):
    resolve_outcomes(engine)
    before = _scalar(engine, "SELECT count(*) FROM prediction_outcomes")
    assert resolve_outcomes(engine) == 0
    assert _scalar(engine, "SELECT count(*) FROM prediction_outcomes") == before


def test_rolling_series_is_populated_and_idempotent(engine, backfilled):
    resolve_outcomes(engine)
    summary = update_performance_metrics(engine)
    assert summary["rows_written"] > 0

    snapshot = "SELECT count(*), sum(qlike), sum(n_outcomes) FROM performance_metrics"
    with engine.connect() as conn:
        before = conn.execute(text(snapshot)).one()
    update_performance_metrics(engine)
    with engine.connect() as conn:
        after = conn.execute(text(snapshot)).one()
    assert before == after  # re-running leaves the table unchanged

    cfg = load_performance_config()
    bad = _scalar(
        engine,
        "SELECT count(*) FROM performance_metrics "
        "WHERE window_days <> :w OR n_outcomes < :m OR qlike < 0 OR mae < 0",
        w=cfg.rolling_window_days,
        m=cfg.min_outcomes,
    )
    assert bad == 0


def test_backfill_outcomes_never_enter_a_live_series(engine, backfilled):
    # Every rolling point is labelled with the source of the outcomes in it, and no point
    # pools both: in-sample backfill errors can never be read as live accuracy.
    resolve_outcomes(engine)
    update_performance_metrics(engine)
    sources = {r[0] for r in _all(engine, "SELECT DISTINCT source FROM performance_metrics")}
    assert "backfill" in sources and sources <= {"live", "backfill"}
    pooled = _scalar(
        engine,
        """
        SELECT count(*) FROM performance_metrics m
        WHERE m.n_outcomes > (
            SELECT count(*) FROM prediction_outcomes o
            JOIN predictions p ON p.prediction_id = o.prediction_id
            WHERE p.model_name = m.model_name AND p.model_version = m.model_version
              AND p.source = m.source
              AND p.as_of_date BETWEEN m.window_start AND m.metric_date
        )
        """,
    )
    assert pooled == 0  # each point's count is covered by its own source's outcomes


def test_early_as_of_date_resolves_nothing(engine, backfilled):
    assert resolve_outcomes(engine, as_of_date=date(2000, 1, 3)) == 0
