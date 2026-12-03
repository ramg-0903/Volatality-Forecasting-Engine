"""Integration tests for the delayed-label loop (build-plan section 10.3 / Day 23).

Marked ``integration``: needs Postgres (features, predictions, outcomes) and a Production
model. Verifies the done-when: matured predictions join to outcomes and the rolling error
series is populated -- and that every step is idempotent and never scores early.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.target import TARGET_COLUMN
from volatility_mlops.models.registry import get_production_info, load_production_model
from volatility_mlops.monitoring.backfill import backfill_predictions
from volatility_mlops.monitoring.performance import (
    load_performance_config,
    update_performance_metrics,
)
from volatility_mlops.monitoring.resolve import CHANGE_TOLERANCE, resolve_outcomes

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
    n = backfill_predictions(engine, load_production_model(), info, n_days=BACKFILL_DAYS)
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
    backfill_predictions(engine, load_production_model(), backfilled, n_days=BACKFILL_DAYS)
    after = _scalar(engine, "SELECT count(*) FROM predictions WHERE source = 'backfill'")
    assert before == after > 0


PROBE_MODEL = "probe-maturity-test"


@pytest.fixture
def probe(engine):
    """Insert hand-made predictions on a real labelled feature row; removed afterwards.

    Each probe sets ``resolves_on`` independently of the row's ``target_available_on``,
    which never happens for rows written by the flow (both come from the same calendar).
    That is the point: with the two dates apart, each maturity condition in the resolver
    is the ONLY thing standing between the probe and an early score, so deleting either
    condition from the query makes one of these tests fail.
    """
    with engine.connect() as conn:
        row = conn.execute(
            text(
                f"""
                SELECT ticker, trade_date, target_available_on FROM features
                WHERE {TARGET_COLUMN} IS NOT NULL
                ORDER BY trade_date DESC, ticker LIMIT 1
                """
            )
        ).one()
    made: list[int] = []

    def make(resolves_on: date) -> int:
        with engine.begin() as conn:
            pid = conn.execute(
                text(
                    """
                    INSERT INTO predictions (ticker, as_of_date, horizon_days, predicted_vol,
                        model_name, model_version, model_stage, resolves_on, source)
                    VALUES (:t, :d, 21, 0.2, :m, :v, 'None', :r, 'backfill')
                    RETURNING prediction_id
                    """
                ),
                {
                    "t": row.ticker,
                    "d": row.trade_date,
                    "m": PROBE_MODEL,
                    "v": f"probe-{len(made)}",
                    "r": resolves_on,
                },
            ).scalar_one()
        made.append(pid)
        return pid

    yield row.target_available_on, make
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM prediction_outcomes WHERE prediction_id = ANY(:ids)"),
            {"ids": made},
        )
        conn.execute(text("DELETE FROM predictions WHERE prediction_id = ANY(:ids)"), {"ids": made})


def _is_scored(engine, pid: int) -> bool:
    return bool(
        _scalar(
            engine, "SELECT count(*) FROM prediction_outcomes WHERE prediction_id = :id", id=pid
        )
    )


def test_label_observability_is_enforced_even_when_resolves_on_is_early(engine, probe):
    # Like a prediction written before an unscheduled closure was announced: its
    # resolves_on is a session early. Only `target_available_on <= as_of` protects it.
    available, make = probe
    pid = make(resolves_on=available - timedelta(days=5))
    resolve_outcomes(engine, as_of_date=available - timedelta(days=1))
    assert not _is_scored(engine, pid)  # due by resolves_on, but the answer does not exist
    resolve_outcomes(engine, as_of_date=available)
    assert _is_scored(engine, pid)


def test_resolves_on_is_enforced_even_when_the_label_already_exists(engine, probe):
    # The frozen table already holds the answer, but the prediction is not due yet.
    # Only `resolves_on <= as_of` protects it.
    available, make = probe
    due = available + timedelta(days=5)
    pid = make(resolves_on=due)
    resolve_outcomes(engine, as_of_date=due - timedelta(days=1))
    assert not _is_scored(engine, pid)
    resolve_outcomes(engine, as_of_date=due)
    assert _is_scored(engine, pid)


def _outcome(engine, pid: int):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT o.predicted_vol, o.realized_vol, o.abs_error, o.resolved_at, "
                f"p.predicted_vol AS current_forecast, f.{TARGET_COLUMN} AS current_label "
                "FROM prediction_outcomes o JOIN predictions p USING (prediction_id) "
                "JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date "
                "WHERE o.prediction_id = :id"
            ),
            {"id": pid},
        ).one()


def _consistent(o) -> bool:
    return (
        abs(o.predicted_vol - o.current_forecast) <= 1e-12
        and abs(o.realized_vol - o.current_label) <= 1e-12
        and abs(float(o.abs_error) - abs(float(o.realized_vol - o.predicted_vol))) < 1e-12
    )


@pytest.fixture
def scored_backfill(engine, backfilled):
    """One resolved backfill prediction; its forecast and label are restored afterwards."""
    resolve_outcomes(engine)
    with engine.connect() as conn:
        row = conn.execute(
            text(
                f"""
                SELECT p.prediction_id, p.ticker, p.as_of_date, p.predicted_vol,
                       f.{TARGET_COLUMN} AS label
                FROM predictions p JOIN prediction_outcomes o USING (prediction_id)
                JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
                WHERE p.source = 'backfill' ORDER BY p.prediction_id LIMIT 1
                """
            )
        ).one()
    yield row
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE predictions SET predicted_vol = :v WHERE prediction_id = :id"),
            {"v": row.predicted_vol, "id": row.prediction_id},
        )
        conn.execute(
            text(f"UPDATE features SET {TARGET_COLUMN} = :y WHERE ticker = :t AND trade_date = :d"),
            {"y": row.label, "t": row.ticker, "d": row.as_of_date},
        )
    resolve_outcomes(engine)
    assert _consistent(_outcome(engine, row.prediction_id))


def test_a_changed_forecast_is_rescored(engine, scored_backfill):
    pid = scored_backfill.prediction_id
    with engine.begin() as conn:  # e.g. a daily-flow re-run overwrote the forecast
        conn.execute(
            text(
                "UPDATE predictions SET predicted_vol = predicted_vol * 1.25 "
                "WHERE prediction_id = :id"
            ),
            {"id": pid},
        )
    assert not _consistent(_outcome(engine, pid))  # the stored outcome is now stale
    assert resolve_outcomes(engine) == 1  # exactly the changed one is re-scored
    assert _consistent(_outcome(engine, pid))


def test_a_corrected_label_is_rescored(engine, scored_backfill):
    pid = scored_backfill.prediction_id
    with engine.begin() as conn:  # e.g. features rebuilt after a provider price correction
        conn.execute(
            text(
                f"UPDATE features SET {TARGET_COLUMN} = {TARGET_COLUMN} * 1.1 "
                "WHERE ticker = :t AND trade_date = :d"
            ),
            {"t": scored_backfill.ticker, "d": scored_backfill.as_of_date},
        )
    assert resolve_outcomes(engine) >= 1  # every prediction on that row is re-scored
    assert _consistent(_outcome(engine, pid))
    # A label stored with more digits than a float holds must not be re-scored forever.
    assert resolve_outcomes(engine) == 0


def test_a_label_moved_by_rounding_noise_is_not_rescored(engine, scored_backfill):
    # A dividend re-adjustment re-rounds stored prices and moves labels by ~1e-8: the
    # same truth, so the outcome must not be rewritten (that would churn every dividend).
    with engine.begin() as conn:
        conn.execute(
            text(
                f"UPDATE features SET {TARGET_COLUMN} = {TARGET_COLUMN} * (1 + 1e-8) "
                "WHERE ticker = :t AND trade_date = :d"
            ),
            {"t": scored_backfill.ticker, "d": scored_backfill.as_of_date},
        )
    assert resolve_outcomes(engine) == 0


def test_unchanged_outcomes_are_not_rewritten(engine, backfilled):
    resolve_outcomes(engine)
    stamp = "SELECT count(*), max(resolved_at) FROM prediction_outcomes"
    with engine.connect() as conn:
        before = conn.execute(text(stamp)).one()
    assert resolve_outcomes(engine) == 0
    with engine.connect() as conn:
        assert conn.execute(text(stamp)).one() == before  # resolved_at untouched too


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
        f"""
        SELECT count(*) FROM prediction_outcomes o
        JOIN predictions p ON p.prediction_id = o.prediction_id
        JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
        WHERE abs(o.realized_vol - f.target_fwd_rv_21) > {CHANGE_TOLERANCE}
           OR abs(o.abs_error - abs(o.realized_vol - p.predicted_vol)) > {CHANGE_TOLERANCE}
           OR abs(o.predicted_vol - p.predicted_vol) > {CHANGE_TOLERANCE}
        """,
    )
    assert mismatches == 0  # truth is the label, forecast is the prediction, errors match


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


def _table_hash(engine, table: str):
    return _scalar(
        engine,
        "SELECT count(*)::text || ':' || coalesce(sum(hashtextextended(t::text, 0)), 0) "
        f"FROM {table} t",
    )


def test_rolling_series_is_populated_and_idempotent(engine, backfilled):
    resolve_outcomes(engine)
    assert update_performance_metrics(engine)["points"] > 0
    before = _table_hash(engine, "performance_metrics")
    update_performance_metrics(engine)
    assert _table_hash(engine, "performance_metrics") == before  # byte-for-byte, timestamps too

    cfg = load_performance_config()
    bad = _scalar(
        engine,
        "SELECT count(*) FROM performance_metrics "
        "WHERE window_days <> :w OR n_outcomes < :m OR qlike < 0 OR mae < 0",
        w=cfg.rolling_window_days,
        m=cfg.min_outcomes,
    )
    assert bad == 0


def test_every_point_is_labelled_with_one_source(engine, backfilled):
    # Backfill errors are in-sample: every point says which source it pools (the pooling
    # rule itself is unit-tested; frozen dev data has no matured live outcomes).
    resolve_outcomes(engine)
    update_performance_metrics(engine)
    sources = {r[0] for r in _all(engine, "SELECT DISTINCT source FROM performance_metrics")}
    assert "backfill" in sources and sources <= {"live", "backfill"}


def test_points_no_longer_produced_are_deleted(engine, backfilled):
    # The series is recomputed in full; a point that disappears from it (here: every
    # window falls below an impossible min_outcomes) must not linger in the table.
    resolve_outcomes(engine)
    n = update_performance_metrics(engine)["points"]
    cfg = load_performance_config()
    impossible = replace(cfg, min_outcomes=10**9)
    assert update_performance_metrics(engine, impossible)["points"] == 0
    assert _scalar(engine, "SELECT count(*) FROM performance_metrics") == 0
    assert update_performance_metrics(engine)["points"] == n  # rebuilt from the outcomes
