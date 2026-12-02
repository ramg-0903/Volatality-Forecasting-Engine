"""Backfill past predictions so the resolve loop can be demonstrated (Day 23).

The dev database is frozen: every live prediction is for a date whose 21-day future has
not happened in the data, so none of them will ever resolve. This module runs the
current Production model (loaded from the registry by stage, rule 6) over the most recent
``backfill_days`` trading days that *do* have a realized label, and writes ordinary
prediction rows marked ``source = 'backfill'``.

**What these rows are, and are not.** Each backfilled forecast for date *t* uses only
features available at the close of *t* (the feature table guarantees that), so it is a
genuine point-in-time forecast. But the Production model was *trained* on these same
dates, so its errors here are in-sample and will look better than true live accuracy.
They demonstrate the scoring mechanism end to end; they are not an accuracy claim. The
``source`` column keeps them from ever being mistaken for live predictions.

Run once::

    python -m volatility_mlops.monitoring.backfill               # config backfill_days
    python -m volatility_mlops.monitoring.backfill --days 120
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.features.target import TARGET_COLUMN
from volatility_mlops.flows.daily import load_flows_config, upsert_prediction_frame
from volatility_mlops.models.registry import get_production_info, load_production_model
from volatility_mlops.monitoring.performance import load_performance_config

log = logging.getLogger(__name__)


def load_backfill_features(engine: Engine, feature_cols: list[str], n_days: int) -> pd.DataFrame:
    """Feature rows for the latest ``n_days`` trading days that have a realized label."""
    select_cols = ", ".join(["ticker", "trade_date", *feature_cols])
    query = text(
        f"""
        WITH labelled AS (
            SELECT DISTINCT trade_date FROM features
            WHERE {TARGET_COLUMN} IS NOT NULL
            ORDER BY trade_date DESC
            LIMIT :n
        )
        SELECT {select_cols} FROM features
        WHERE trade_date IN (SELECT trade_date FROM labelled)
          AND {TARGET_COLUMN} IS NOT NULL
        ORDER BY trade_date, ticker
        """
    )
    df = pd.read_sql(query, engine, params={"n": n_days}, parse_dates=["trade_date"])
    df["trade_date"] = df["trade_date"].dt.date
    return df


def backfill_predictions(
    engine: Engine, model: Any, info: dict[str, Any], n_days: int, horizon_days: int
) -> int:
    """Forecast past labelled dates with ``model`` and upsert them as backfill rows.

    Args:
        engine: Application-database engine.
        model: A loaded model with ``predict`` returning annualized vol levels.
        info: Registry metadata of ``model`` (name, version, stage).
        n_days: How many of the latest labelled trading days to backfill.
        horizon_days: Forecast horizon in business days (sets ``resolves_on``).

    Returns:
        The number of prediction rows upserted.
    """
    feature_cols = load_feature_contract().feature_names()
    df = load_backfill_features(engine, feature_cols, n_days)
    if df.empty:
        return 0
    preds = np.asarray(model.predict(df[feature_cols]), dtype=float)
    if preds.shape[0] != len(df):
        raise ValueError(f"forecast count {preds.shape[0]} != {len(df)} feature rows")
    frame = df[["ticker", "trade_date"]].assign(predicted_vol=preds)
    return upsert_prediction_frame(engine, frame, info, horizon_days, source="backfill")


def main(argv: list[str] | None = None) -> int:
    """Backfill predictions for past labelled dates with the Production model."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Backfill predictions for past labelled dates.")
    parser.add_argument("--days", type=int, help="labelled trading days to backfill")
    args = parser.parse_args(argv)

    info = get_production_info()
    if not info:
        raise RuntimeError("No Production model in the registry; run `make register` first.")
    n_days = args.days or load_performance_config().backfill_days
    n = backfill_predictions(
        get_engine(),
        load_production_model(),
        info,
        n_days=n_days,
        horizon_days=load_flows_config().prediction_horizon_days,
    )
    print(f"backfilled {n} predictions over the latest {n_days} labelled trading days.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
