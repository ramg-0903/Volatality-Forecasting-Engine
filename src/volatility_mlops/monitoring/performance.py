"""Rolling performance metrics from resolved outcomes (build-plan section 10.3 / Day 23).

The lagging half of monitoring. Drift (Day 22) asks "does today's input look like the
training data?" -- answerable today. This asks "was the model actually right?" -- only
answerable once predictions have resolved, so the series always runs ~21 trading days
behind reality.

For each model version and each prediction date ``D``, the rolling point pools every
resolved prediction made over the trailing ``rolling_window_days`` prediction dates
ending at ``D`` -- across the whole universe -- and computes MAE, RMSE, QLIKE, and the
Mincer-Zarnowitz slope/R-squared with the same functions used in validation
(``metrics/metrics.py``). Points are emitted only for a *full* window with at least
``min_outcomes`` resolved predictions, so every point on the chart means the same thing.

The series is kept per model version AND per prediction source, so it can be compared
against that model's own validation baseline (Day 24) and nothing is ever pooled across
models or sources. ``source='backfill'`` points are in-sample (the backfilled dates
overlap the model's training data): they demonstrate the mechanism and must never be
reported as live accuracy. Only ``source='live'`` points measure the model in production.

Run once::

    python -m volatility_mlops.monitoring.performance
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.metrics.metrics import compute_metrics

log = logging.getLogger(__name__)

PERFORMANCE_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "performance.yml"

METRIC_COLUMNS = ["mae", "rmse", "qlike", "mz_slope", "mz_r2"]


@dataclass(frozen=True)
class PerformanceConfig:
    """Performance-monitoring parameters from ``config/performance.yml``."""

    rolling_window_days: int
    min_outcomes: int
    backfill_days: int


def load_performance_config(path: Path = PERFORMANCE_CONFIG_PATH) -> PerformanceConfig:
    """Load performance-monitoring parameters from ``performance.yml``."""
    data = yaml.safe_load(path.read_text())
    return PerformanceConfig(
        rolling_window_days=int(data["rolling_window_days"]),
        min_outcomes=int(data["min_outcomes"]),
        backfill_days=int(data["backfill_days"]),
    )


def rolling_metrics(outcomes: pd.DataFrame, window_days: int, min_outcomes: int) -> pd.DataFrame:
    """Rolling pooled error metrics per model version and source (pure, no I/O).

    Args:
        outcomes: One row per resolved prediction with ``model_name``, ``model_version``,
            ``source`` (``live``/``backfill``), ``as_of_date``, ``realized_vol``, and
            ``predicted_vol`` (annualized levels).
        window_days: Number of consecutive prediction dates pooled into each point.
        min_outcomes: Minimum resolved predictions a window needs to be reported.

    Returns:
        One row per (model, source, metric_date) with ``window_days``, ``window_start``,
        ``n_outcomes`` and the metric columns. Only full windows are reported.
    """
    rows: list[dict[str, Any]] = []
    for (name, version, source), group in outcomes.groupby(
        ["model_name", "model_version", "source"]
    ):
        # stable: keep the input order within a date (deterministic float sums)
        group = group.sort_values("as_of_date", kind="stable")
        dates = np.sort(group["as_of_date"].unique())
        as_of = group["as_of_date"].to_numpy()
        realized = group["realized_vol"].to_numpy(dtype=float)
        predicted = group["predicted_vol"].to_numpy(dtype=float)

        for end in range(window_days - 1, len(dates)):
            start_date, end_date = dates[end - window_days + 1], dates[end]
            # rows are sorted by date, so the window is one contiguous slice
            lo = np.searchsorted(as_of, start_date, side="left")
            hi = np.searchsorted(as_of, end_date, side="right")
            if hi - lo < min_outcomes:
                continue
            m = compute_metrics(realized[lo:hi], predicted[lo:hi])
            rows.append(
                {
                    "metric_date": end_date,
                    "model_name": name,
                    "model_version": str(version),
                    "source": source,
                    "window_days": window_days,
                    "window_start": start_date,
                    "n_outcomes": m.n,
                    "mae": m.mae,
                    "rmse": m.rmse,
                    "qlike": m.qlike,
                    "mz_slope": m.mz_slope,
                    "mz_r2": m.mz_r2,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "metric_date",
            "model_name",
            "model_version",
            "source",
            "window_days",
            "window_start",
            "n_outcomes",
            *METRIC_COLUMNS,
        ],
    )


_SELECT_RESOLVED = text(
    """
    SELECT p.model_name, p.model_version, p.source, p.as_of_date, p.ticker, p.predicted_vol,
           o.realized_vol
    FROM prediction_outcomes o
    JOIN predictions p ON p.prediction_id = o.prediction_id
    -- ticker breaks ties within a date: a fixed row order makes the float sums, and so
    -- the stored metrics, bit-for-bit reproducible (otherwise re-runs differ in the last
    -- digit and the change-guarded upsert would rewrite every row)
    ORDER BY p.model_name, p.model_version, p.source, p.as_of_date, p.ticker
    """
)

_UPSERT_METRICS = text(
    """
    INSERT INTO performance_metrics
        (metric_date, model_name, model_version, source, window_days, window_start,
         n_outcomes, mae, rmse, qlike, mz_slope, mz_r2)
    VALUES
        (:metric_date, :model_name, :model_version, :source, :window_days, :window_start,
         :n_outcomes, :mae, :rmse, :qlike, :mz_slope, :mz_r2)
    ON CONFLICT (metric_date, model_name, model_version, source) DO UPDATE SET
        window_days  = EXCLUDED.window_days,
        window_start = EXCLUDED.window_start,
        n_outcomes   = EXCLUDED.n_outcomes,
        mae          = EXCLUDED.mae,
        rmse         = EXCLUDED.rmse,
        qlike        = EXCLUDED.qlike,
        mz_slope     = EXCLUDED.mz_slope,
        mz_r2        = EXCLUDED.mz_r2,
        computed_at  = now()
    -- touch the row (and its timestamp) only when a value actually changed: a re-run
    -- with identical inputs leaves the table byte-for-byte unchanged (rule 5)
    WHERE (performance_metrics.window_days, performance_metrics.window_start,
           performance_metrics.n_outcomes, performance_metrics.mae, performance_metrics.rmse,
           performance_metrics.qlike, performance_metrics.mz_slope, performance_metrics.mz_r2)
          IS DISTINCT FROM
          (EXCLUDED.window_days, EXCLUDED.window_start, EXCLUDED.n_outcomes, EXCLUDED.mae,
           EXCLUDED.rmse, EXCLUDED.qlike, EXCLUDED.mz_slope, EXCLUDED.mz_r2)
    """
)


def _nullable(value: Any) -> float | None:
    """Store a non-finite metric (e.g. an undefined R-squared) as SQL NULL."""
    return float(value) if np.isfinite(value) else None


def update_performance_metrics(
    engine: Engine, config: PerformanceConfig | None = None
) -> dict[str, Any]:
    """Recompute the rolling series from all resolved outcomes and upsert it.

    The whole series is recomputed each run (resolved outcomes are small), so a late
    resolution correctly updates every window it falls in; the upsert makes re-runs
    leave the table unchanged.

    Returns:
        A summary: number of rows written and the latest point per model and source.
    """
    cfg = config or load_performance_config()
    resolved = pd.read_sql(_SELECT_RESOLVED, engine)
    series = rolling_metrics(resolved, cfg.rolling_window_days, cfg.min_outcomes)
    if series.empty:
        log.info("performance: no full %d-day window yet", cfg.rolling_window_days)
        return {"rows_written": 0, "latest": []}

    records = [
        {
            **{
                k: r[k]
                for k in ("metric_date", "model_name", "model_version", "source", "window_start")
            },
            "window_days": int(r["window_days"]),
            "n_outcomes": int(r["n_outcomes"]),
            **{k: _nullable(r[k]) for k in METRIC_COLUMNS},
        }
        for r in series.to_dict("records")
    ]
    with engine.begin() as conn:
        conn.execute(_UPSERT_METRICS, records)

    latest = (
        series.sort_values("metric_date")
        .groupby(["model_name", "model_version", "source"])
        .tail(1)
        .to_dict("records")
    )
    return {"rows_written": len(records), "latest": latest}


def main(argv: list[str] | None = None) -> int:
    """Recompute the rolling performance series once."""
    logging.basicConfig(level=logging.INFO)
    summary = update_performance_metrics(get_engine())
    print(f"performance: wrote {summary['rows_written']} rolling points.")
    for p in summary["latest"]:
        print(
            f"  {p['model_name']} v{p['model_version']} [{p['source']}] @ {p['metric_date']}: "
            f"QLIKE {p['qlike']:.4f}  MAE {p['mae']:.4f}  MZ slope {p['mz_slope']:.3f}  "
            f"(n={p['n_outcomes']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
