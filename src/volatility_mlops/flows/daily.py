"""Prefect daily inference flow (build-plan section 9.1 / Day 19).

Chains the daily inference path into one scheduled pipeline::

    ingest prices -> ingest macro -> quality gate -> rebuild features
        -> load Production model -> write predictions
        -> resolve matured predictions -> recompute rolling performance metrics

Policies (section 9.1):

* The two **ingestion** tasks retry (3x, backoff); everything downstream fails fast.
* The **quality gate** raises on an error-severity failure, which halts the flow
  *before* any prediction is written -- never predict on data you do not trust.
* All writes are idempotent upserts, so re-running a date overwrites rather than
  appends. The ingestion window overlaps the previous few trading days to pick up
  late provider corrections.

The resolve and rolling-metrics steps (Day 23) close the delayed-label loop: each run
scores the predictions made ~21 trading days earlier. Drift and alert wiring (the rest of
section 9.1) is Day 24.

Every forecast goes through ``upsert_prediction_frame``, whose checks are listed there.
A ``live`` forecast must be genuinely live: out of sample for the model AND made before
its answer was known. So ``--date`` on a past date whose outcome is already in the data
is refused -- use ``make backfill-predictions`` for those (in-sample demo rows).

Run once::

    python -m volatility_mlops.flows.daily            # as of today
    python -m volatility_mlops.flows.daily --date 2026-09-09
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from prefect import flow, task
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.build import build_features
from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.features.target import HORIZON, TARGET_COLUMN
from volatility_mlops.ingestion.macro import FredCsvProvider, ingest_macro, load_macro_series
from volatility_mlops.ingestion.ohlcv import ingest_ohlcv
from volatility_mlops.ingestion.providers import YFinanceProvider
from volatility_mlops.ingestion.universe import load_universe, seed_dim_ticker
from volatility_mlops.models.registry import (
    TRAIN_END_TAG,
    get_production_info,
    load_production_model,
    model_train_end,
)
from volatility_mlops.monitoring.performance import update_performance_metrics
from volatility_mlops.monitoring.resolve import resolve_outcomes
from volatility_mlops.quality.runner import run_quality_checks
from volatility_mlops.trading_calendar import add_trading_days, is_trading_day

log = logging.getLogger(__name__)

# repo_root/src/volatility_mlops/flows/daily.py -> parents[3] == repo root
FLOWS_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "flows.yml"


@dataclass(frozen=True)
class FlowsConfig:
    """Orchestration parameters from ``config/flows.yml`` (daily and weekly flows)."""

    ingest_lookback_days: int
    schedule_cron: str
    retrain_cron: str = "0 2 * * 6"
    row_count_drop_tolerance: float = 0.02


def load_flows_config(path: Path = FLOWS_CONFIG_PATH) -> FlowsConfig:
    """Load orchestration parameters from ``flows.yml`` (weekly keys are optional)."""
    data = yaml.safe_load(path.read_text())
    return FlowsConfig(
        ingest_lookback_days=int(data["ingest_lookback_days"]),
        schedule_cron=str(data["schedule_cron"]),
        retrain_cron=str(data.get("retrain_cron", "0 2 * * 6")),
        row_count_drop_tolerance=float(data.get("row_count_drop_tolerance", 0.02)),
    )


# --------------------------------------------------------------------------------------
# Batch inference writer
# --------------------------------------------------------------------------------------
_UPSERT_PREDICTIONS = text(
    """
    INSERT INTO predictions
        (ticker, as_of_date, horizon_days, predicted_vol,
         model_name, model_version, model_stage, resolves_on, source)
    VALUES
        (:ticker, :as_of, :horizon, :vol, :name, :version, :stage, :resolves, :source)
    ON CONFLICT (ticker, as_of_date, model_name, model_version, source) DO UPDATE SET
        predicted_vol = EXCLUDED.predicted_vol,
        model_stage   = EXCLUDED.model_stage,
        resolves_on   = EXCLUDED.resolves_on,
        horizon_days  = EXCLUDED.horizon_days
    -- an issued live forecast is a record: a re-run never rewrites it (not even by
    -- rounding noise); only backfill rows are recomputed
    WHERE predictions.source = 'backfill'
    """
)
# source is part of the key, so a write can never relabel a row; created_at is not in the
# SET list, so it keeps the time the forecast was first made. A live row is never updated
# at all (the WHERE above), and _require_live_unchanged refuses a re-run whose forecast
# differs materially, so a changed forecast is reported instead of silently dropped.
#
# The horizon is not a parameter: a forecast is scored against the label, so it must
# mature exactly when the label does -- HORIZON sessions after the as-of date.

PREDICTION_SOURCES = ("live", "backfill")

#: A re-computed live forecast within this relative distance of the issued one is the same
#: forecast (rounding noise, e.g. after a price re-adjustment); beyond it, it is refused.
LIVE_RERUN_TOLERANCE = 1e-6


def _require_stamp(info: dict[str, Any]) -> None:
    """Refuse to write a prediction that cannot be traced to a registry version."""
    if not info.get("name") or not info.get("version"):
        raise ValueError("Refusing to write predictions without a model name/version stamp.")


def _require_out_of_sample(dates: list[date], info: dict[str, Any]) -> None:
    """Refuse ``live`` forecasts whose as-of date overlaps the model's training data.

    The model was fit on labels up to ``train_end``; the label of that row covers the
    ``HORIZON`` sessions after it. A forecast made at the close of ``d`` targets the
    sessions after ``d``, so it is out of sample only when ``d`` is at least ``HORIZON``
    sessions after ``train_end``.
    """
    train_end = model_train_end(info)
    if train_end is None:
        raise ValueError(
            f"model {info['name']} v{info['version']} has no {TRAIN_END_TAG!r} tag, so it "
            "cannot be verified that its forecasts are out of sample; refusing a live write"
        )
    first_live = add_trading_days(train_end, HORIZON)
    early = sorted({d for d in dates if d < first_live})
    if early:
        raise ValueError(
            f"as-of dates {early[0]}..{early[-1]} overlap the training data of model "
            f"v{info['version']} (labels through {train_end}, realized volatility seen "
            f"through {first_live}); forecasts for them are in-sample and cannot be written "
            "as 'live' -- use source='backfill' (make backfill-predictions)"
        )


def _require_answer_unknown(engine: Engine, frame: pd.DataFrame) -> None:
    """Refuse ``live`` forecasts whose realized outcome is already in ``features``.

    A forecast written after its answer exists is not a live forecast, whatever the
    model's training span (e.g. ``--date`` rerun on an old, out-of-sample date).
    """
    with engine.connect() as conn:
        known = conn.execute(
            text(
                f"SELECT ticker, trade_date FROM features "
                f"WHERE trade_date = ANY(:dates) AND {TARGET_COLUMN} IS NOT NULL"
            ),
            {"dates": sorted(set(frame["trade_date"]))},
        ).all()
    clash = set(known) & set(zip(frame["ticker"], frame["trade_date"], strict=True))
    if clash:
        dates = sorted({d for _, d in clash})
        raise ValueError(
            f"the outcome of as-of dates {dates[0]}..{dates[-1]} is already known, so a "
            "forecast for them is not live -- use source='backfill' (make backfill-predictions)"
        )


def _require_live_unchanged(engine: Engine, frame: pd.DataFrame, info: dict[str, Any]) -> None:
    """Refuse to change a ``live`` forecast that was already issued.

    A live forecast is a record of what the model said at the close of its as-of date; if
    the features were corrected afterwards, rewriting it would make the stored forecast
    one that was never actually made. Re-writing the same value (an identical re-run) is
    allowed, and so is a change below ``LIVE_RERUN_TOLERANCE`` (relative): re-adjusted
    prices are re-rounded, which moves features -- and so a re-computed forecast -- in the
    8th digit. Either way the stored value is kept.
    """
    with engine.connect() as conn:
        issued = conn.execute(
            text(
                "SELECT ticker, as_of_date, predicted_vol FROM predictions "
                "WHERE source = 'live' AND model_name = :name AND model_version = :version "
                "AND as_of_date = ANY(:dates)"
            ),
            {
                "name": info["name"],
                "version": str(info["version"]),
                "dates": sorted(set(frame["trade_date"])),
            },
        ).all()
    keys = zip(frame["ticker"], frame["trade_date"], strict=True)
    new = dict(zip(keys, frame["predicted_vol"], strict=True))
    changed = sorted(
        (t, d)
        for t, d, v in issued
        if (t, d) in new and abs(new[(t, d)] / float(v) - 1.0) > LIVE_RERUN_TOLERANCE
    )
    if changed:
        raise ValueError(
            f"{len(changed)} live forecasts already issued would change (e.g. {changed[0]}); "
            "a live forecast is never rewritten after it was made"
        )


def upsert_prediction_frame(
    engine: Engine,
    frame: pd.DataFrame,
    info: dict[str, Any],
    source: str = "live",
) -> int:
    """Validate a batch of forecasts and upsert it into ``predictions``.

    The single write path for forecasts, shared by the daily flow (``source="live"``)
    and the monitoring backfill (``source="backfill"``), so both pass the same checks.

    Args:
        engine: Application-database engine.
        frame: Columns ``ticker``, ``trade_date`` (the as-of date), and ``predicted_vol``
            (annualized vol level).
        info: Registry metadata; must contain non-empty ``name`` and ``version``.
        source: ``"live"`` (out of sample for the model, written before its outcome was
            known) or ``"backfill"`` (generated after the fact for past dates; in-sample).

    ``resolves_on`` is the trading day ``HORIZON`` sessions after the as-of date.

    Returns:
        The number of rows upserted.

    Raises:
        ValueError: On a missing stamp, an unknown source, a non-finite or non-positive
            forecast, an as-of date that is not a trading day, a duplicate key, or -- for
            ``live`` -- an as-of date inside the model's training data, one whose outcome
            is already known, or a change to a live forecast already issued.
    """
    _require_stamp(info)
    if source not in PREDICTION_SOURCES:
        raise ValueError(f"unknown prediction source {source!r}; expected {PREDICTION_SOURCES}")
    if frame.empty:
        return 0

    preds = frame["predicted_vol"].to_numpy(dtype=float)
    good = np.isfinite(preds) & (preds > 0.0)
    if not good.all():
        bad = frame.loc[~good, "ticker"].tolist()
        raise ValueError(f"model produced non-finite or non-positive volatility for: {bad}")

    # A forecast is made at a market close, so its as-of date must be a trading day.
    dates = sorted(set(frame["trade_date"]))
    off_calendar = [d for d in dates if not is_trading_day(d)]
    if off_calendar:
        raise ValueError(f"as-of dates are not NYSE trading days: {off_calendar}")
    if frame.duplicated(subset=["ticker", "trade_date"]).any():
        raise ValueError("duplicate (ticker, as_of_date) in the prediction batch")
    if source == "live":
        _require_out_of_sample(dates, info)
        _require_answer_unknown(engine, frame)
        _require_live_unchanged(engine, frame, info)

    resolves = {d: add_trading_days(d, HORIZON) for d in dates}
    df = frame.assign(resolves_on=frame["trade_date"].map(resolves))

    records = [
        {
            "ticker": r["ticker"],
            "as_of": r["trade_date"],
            "horizon": HORIZON,
            "vol": float(r["predicted_vol"]),
            "name": info["name"],
            "version": str(info["version"]),
            "stage": info.get("stage"),
            "resolves": r["resolves_on"],
            "source": source,
        }
        for r in df[["ticker", "trade_date", "predicted_vol", "resolves_on"]].to_dict("records")
    ]
    with engine.begin() as conn:
        conn.execute(_UPSERT_PREDICTIONS, records)
    return len(records)


def write_predictions(
    engine: Engine,
    model: Any,
    info: dict[str, Any],
    as_of_date: date | None = None,
) -> int:
    """Forecast every universe member on the latest feature date and upsert the predictions.

    The batch is made for ONE date: the latest ``trade_date`` in ``features`` (on or before
    ``as_of_date`` if given). A member with no feature row on that date gets no forecast
    and is named in a warning -- it is never silently given a forecast from an older row.

    Written as ``source="live"`` through ``upsert_prediction_frame`` (all checks live there).

    Args:
        engine: Application-database engine.
        model: A loaded model with ``predict`` returning annualized vol *levels*.
        info: Registry metadata; must contain non-empty ``name`` and ``version``.
        as_of_date: Upper bound on the feature date; the latest date if omitted.

    Returns:
        The number of prediction rows upserted.

    Raises:
        ValueError: From ``upsert_prediction_frame`` (e.g. an in-sample or already-resolved
            as-of date).
    """
    feature_cols = load_feature_contract().feature_names()
    with engine.connect() as conn:
        target = conn.execute(
            text("SELECT max(trade_date) FROM features WHERE trade_date <= :as_of"),
            {"as_of": as_of_date or date.max},
        ).scalar_one()
    if target is None:
        return 0
    select_cols = ", ".join(["ticker", "trade_date", *feature_cols])
    df = pd.read_sql(
        text(f"SELECT {select_cols} FROM features WHERE trade_date = :d ORDER BY ticker"),
        engine,
        params={"d": target},
        parse_dates=["trade_date"],
    )
    df["trade_date"] = df["trade_date"].dt.date

    expected = [m.ticker for m in load_universe().members]
    missing = sorted(set(expected) - set(df["ticker"]))
    if missing:
        log.warning(
            "no feature row on %s for %d of %d universe members, so no forecast for: %s",
            target,
            len(missing),
            len(expected),
            ", ".join(missing),
        )
    if df.empty:
        return 0

    preds = np.asarray(model.predict(df[feature_cols]), dtype=float)
    frame = df[["ticker", "trade_date"]].assign(predicted_vol=preds)  # raises on a length mismatch
    return upsert_prediction_frame(engine, frame, info, source="live")


# --------------------------------------------------------------------------------------
# Prefect tasks (thin wrappers; build their own engine so inputs stay serializable).
# --------------------------------------------------------------------------------------
@task(retries=3, retry_delay_seconds=[5, 15, 45])
def ingest_prices(start: date, end: date) -> int:
    """Seed the universe and ingest OHLCV over the overlap window (retried)."""
    engine = get_engine()
    universe = load_universe()
    seed_dim_ticker(engine, universe)
    # history_start: a ticker the provider re-adjusted (dividend/split) is re-fetched in
    # full, so its stored history stays on one price scale (see ingestion/ohlcv.py).
    return ingest_ohlcv(
        engine,
        YFinanceProvider(),
        universe.all_tickers(),
        start,
        end,
        history_start=universe.history_start,
    ).rows_written


@task(retries=3, retry_delay_seconds=[5, 15, 45])
def ingest_macro_series(start: date, end: date) -> int:
    """Ingest the configured FRED macro series over the overlap window (retried)."""
    engine = get_engine()
    return ingest_macro(engine, FredCsvProvider(), load_macro_series(), start, end).rows_written


@task
def quality_gate(start: date, end: date, run_date: date) -> None:
    """Run the data quality gate; raises QualityGateError on error-severity failure."""
    run_quality_checks(get_engine(), start=start, end=end, run_date=run_date, raise_on_error=True)


@task
def rebuild_features() -> int:
    """Rebuild the features table from raw data (idempotent)."""
    return build_features(get_engine())


@task
def write_predictions_step(as_of_date: date | None) -> int:
    """Load the Production model by stage and write its forecasts."""
    info = get_production_info()
    if not info:
        raise RuntimeError("No Production model in the registry; cannot write predictions.")
    model = load_production_model()
    return write_predictions(get_engine(), model, info, as_of_date)


@task
def resolve_step(as_of_date: date) -> int:
    """Score every prediction whose 21-day outcome has now been observed."""
    return resolve_outcomes(get_engine(), as_of_date)


@task
def performance_step() -> int:
    """Recompute the rolling error series from resolved outcomes."""
    return int(update_performance_metrics(get_engine())["points"])


@flow(name="daily-inference")
def daily_inference(as_of_date: date | None = None, lookback_days: int | None = None) -> int:
    """Run the daily path end to end; returns the number of predictions written."""
    config = load_flows_config()
    lookback = lookback_days if lookback_days is not None else config.ingest_lookback_days
    end = as_of_date or date.today()
    start = add_trading_days(end, -lookback)

    ingest_prices(start, end)
    ingest_macro_series(start, end)
    quality_gate(start, end, end)  # raises -> halts before features/predictions
    rebuild_features()
    n_predictions = write_predictions_step(as_of_date)
    # The lagging half of monitoring: score predictions made ~21 trading days ago.
    resolve_step(end)
    performance_step()
    return n_predictions


def serve() -> None:  # pragma: no cover - needs a running Prefect worker (Day 26)
    """Register the flow on its cron schedule (requires a Prefect worker process)."""
    daily_inference.serve(name="daily-inference", cron=load_flows_config().schedule_cron)


def main(argv: list[str] | None = None) -> int:
    """Run the daily flow once for the given (or current) date."""
    parser = argparse.ArgumentParser(description="Run the daily inference flow once.")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="as-of date YYYY-MM-DD; default today"
    )
    args = parser.parse_args(argv)
    n = daily_inference(as_of_date=args.date)
    print(f"daily-inference wrote {n} predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
