"""Delayed-label resolution: score matured predictions (build-plan section 10.3 / Day 23).

A prediction made on date *t* is a forecast of the annualized volatility realized over
trading days *t+1 .. t+21*. That number does not exist until the close of *t+21*, so a
prediction can only be scored ("resolved") 21 trading days after it was made.

Each run:

1. selects predictions that are due (``resolves_on <= as_of``) and either have no
   outcome yet or have an *out-of-date* one (see below);
2. joins each to the realized volatility for its ``(ticker, as_of_date)`` -- the stored
   training label ``features.target_fwd_rv_21``, so the truth is computed by exactly one
   formula (``features/target.py``) -- requiring that the label was observable by
   ``as_of`` (``target_available_on <= as_of``) and is not null;
3. writes the scored forecast, the truth, and the per-prediction errors (absolute,
   squared, QLIKE) to ``prediction_outcomes`` as an idempotent upsert on
   ``prediction_id``.

Re-scoring: an outcome depends on two inputs that can change after it was written -- the
forecast (a daily-flow re-run overwrites ``predicted_vol`` for the same model version)
and the label (a feature rebuild after a provider price correction). Each outcome row
stores both values it was computed from, so an outcome whose stored forecast or truth no
longer matches the current one (beyond float noise) is selected and scored again.
Unchanged outcomes are never rewritten, so a re-run with no changes writes nothing (and
keeps ``resolved_at``).

Why check maturity twice: ``resolves_on`` is set from the NYSE calendar
(``trading_calendar.py``) when the prediction is *written*, so it can only know closures
announced by then. ``target_available_on`` comes from the trading dates that actually
occurred. If an unscheduled closure (e.g. a national day of mourning) is announced after a
prediction was written, its ``resolves_on`` is one session early; requiring both dates to
have passed means nothing is ever scored before its answer exists -- including on a
historical ``--date`` rerun, where the frozen table already holds the answer.

Run once::

    python -m volatility_mlops.monitoring.resolve              # as of today
    python -m volatility_mlops.monitoring.resolve --date 2026-09-09
"""

from __future__ import annotations

import argparse
import logging
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.target import TARGET_COLUMN
from volatility_mlops.metrics.metrics import qlike_terms

log = logging.getLogger(__name__)

_SELECT_MATURED = text(
    f"""
    SELECT p.prediction_id, p.predicted_vol, f.{TARGET_COLUMN} AS realized_vol
    FROM predictions p
    JOIN features f
      ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
    LEFT JOIN prediction_outcomes o
      ON o.prediction_id = p.prediction_id
    WHERE (o.prediction_id IS NULL                                        -- never scored
           OR abs(o.predicted_vol - p.predicted_vol) > :tol               -- forecast changed
           OR abs(o.realized_vol - f.{TARGET_COLUMN}) > :tol)             -- label changed
      AND p.resolves_on <= :as_of
      AND f.target_available_on <= :as_of
      AND f.{TARGET_COLUMN} IS NOT NULL
    ORDER BY p.prediction_id
    """
)

# "Changed" means "differs by more than noise", in annualized vol units. Two kinds of
# noise: values pass through a Python float and ``numeric`` holds more digits (an exact
# comparison would flag the same row every run), and a dividend re-adjustment re-rounds
# the stored prices, moving ~every label of that ticker by ~1e-8 (up to ~6e-7 measured)
# -- re-scoring all of them each ex-dividend day would be churn, not information. Vols
# are O(0.1-1): 1e-6 is a ten-thousandth of a vol point, far below any real revision.
CHANGE_TOLERANCE = 1e-6

_UPSERT_OUTCOMES = text(
    """
    INSERT INTO prediction_outcomes
        (prediction_id, predicted_vol, realized_vol, abs_error, sq_error, qlike)
    VALUES
        (:prediction_id, :predicted_vol, :realized_vol, :abs_error, :sq_error, :qlike)
    ON CONFLICT (prediction_id) DO UPDATE SET
        predicted_vol = EXCLUDED.predicted_vol,
        realized_vol = EXCLUDED.realized_vol,
        abs_error    = EXCLUDED.abs_error,
        sq_error     = EXCLUDED.sq_error,
        qlike        = EXCLUDED.qlike,
        resolved_at  = now()
    """
)


def outcome_errors(realized_vol: pd.Series, predicted_vol: pd.Series) -> pd.DataFrame:
    """Per-prediction errors between realized and predicted annualized vol (pure).

    Args:
        realized_vol: What actually happened over the horizon (annualized vol level).
        predicted_vol: The forecast (annualized vol level), aligned with ``realized_vol``.

    Returns:
        A frame aligned with the inputs with ``abs_error`` and ``sq_error`` (on vol
        levels) and ``qlike`` (on variances; ``nan`` where either vol is non-positive).
    """
    realized = realized_vol.to_numpy(dtype=float)
    predicted = predicted_vol.to_numpy(dtype=float)
    diff = realized - predicted
    return pd.DataFrame(
        {
            "abs_error": np.abs(diff),
            "sq_error": np.square(diff),
            "qlike": qlike_terms(realized, predicted),
        },
        index=realized_vol.index,
    )


def _nullable(value: float) -> float | None:
    """Store a non-finite number as SQL NULL rather than NaN."""
    return float(value) if np.isfinite(value) else None


def resolve_outcomes(engine: Engine, as_of_date: date | None = None) -> int:
    """Score every due prediction that is unscored or whose outcome is out of date.

    Args:
        engine: Application-database engine.
        as_of_date: The date resolution is run "as of"; only predictions whose answer
            was observable by then are scored. Defaults to today.

    Returns:
        The number of outcomes written (new plus re-scored).
    """
    as_of = as_of_date or date.today()
    due = pd.read_sql(_SELECT_MATURED, engine, params={"as_of": as_of, "tol": CHANGE_TOLERANCE})
    if due.empty:
        log.info("resolve %s: no matured predictions to score or re-score", as_of)
        return 0

    errors = outcome_errors(due["realized_vol"], due["predicted_vol"])
    scored = pd.concat([due[["prediction_id", "predicted_vol", "realized_vol"]], errors], axis=1)
    records = [
        {
            "prediction_id": int(r["prediction_id"]),
            "predicted_vol": float(r["predicted_vol"]),
            "realized_vol": float(r["realized_vol"]),
            "abs_error": _nullable(r["abs_error"]),
            "sq_error": _nullable(r["sq_error"]),
            "qlike": _nullable(r["qlike"]),
        }
        for r in scored.to_dict("records")
    ]
    with engine.begin() as conn:
        conn.execute(_UPSERT_OUTCOMES, records)
    log.info("resolve %s: scored %d predictions", as_of, len(records))
    return len(records)


def main(argv: list[str] | None = None) -> int:
    """Resolve matured predictions once for the given (or current) date."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Score matured predictions against outcomes.")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="as-of date YYYY-MM-DD; default today"
    )
    args = parser.parse_args(argv)
    n = resolve_outcomes(get_engine(), as_of_date=args.date)
    print(f"resolved {n} predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
