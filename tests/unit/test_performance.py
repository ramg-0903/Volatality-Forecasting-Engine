"""Unit tests for the rolling performance series (build-plan section 10.3 / Day 23).

Pure: no database. Checks window boundaries, the full-window rule, the minimum-outcomes
rule, per-model and per-source separation, and that the metric values match a hand
computation.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from volatility_mlops.metrics.metrics import compute_metrics
from volatility_mlops.monitoring.performance import load_performance_config, rolling_metrics


def _outcomes(
    n_dates: int, per_date: int = 3, version: str = "1", seed: int = 0, source: str = "backfill"
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = date(2025, 1, 1)
    rows = []
    for d in range(n_dates):
        for k in range(per_date):
            realized = float(rng.uniform(0.1, 0.5))
            rows.append(
                {
                    "model_name": "volatility-challenger",
                    "model_version": version,
                    "source": source,
                    "as_of_date": start + timedelta(days=d),
                    "realized_vol": realized,
                    "predicted_vol": realized * float(rng.uniform(0.8, 1.2)),
                    "ticker": f"T{k}",
                }
            )
    return pd.DataFrame(rows)


def test_only_full_windows_are_reported():
    out = rolling_metrics(_outcomes(10), window_days=4, min_outcomes=1)
    assert len(out) == 10 - 4 + 1  # first point needs 4 dates of history
    assert (out["window_days"] == 4).all()
    assert (out["n_outcomes"] == 4 * 3).all()


def test_window_boundaries_are_the_trailing_dates():
    df = _outcomes(6)
    out = rolling_metrics(df, window_days=3, min_outcomes=1)
    first = out.iloc[0]
    dates = sorted(df["as_of_date"].unique())
    assert first["window_start"] == dates[0]
    assert first["metric_date"] == dates[2]


def test_point_matches_metrics_on_the_window_slice():
    df = _outcomes(8)
    out = rolling_metrics(df, window_days=5, min_outcomes=1)
    last = out.iloc[-1]
    window = df[df["as_of_date"] >= last["window_start"]]
    expected = compute_metrics(window["realized_vol"], window["predicted_vol"])
    assert last["qlike"] == pytest.approx(expected.qlike)
    assert last["mae"] == pytest.approx(expected.mae)
    assert last["mz_slope"] == pytest.approx(expected.mz_slope)


def test_perfect_forecasts_score_zero_error():
    df = _outcomes(5)
    df["predicted_vol"] = df["realized_vol"]
    out = rolling_metrics(df, window_days=3, min_outcomes=1)
    assert np.allclose(out["mae"], 0.0)
    assert np.allclose(out["qlike"], 0.0)


def test_windows_below_min_outcomes_are_skipped():
    out = rolling_metrics(_outcomes(10, per_date=3), window_days=4, min_outcomes=13)
    assert out.empty  # every full window holds exactly 12 outcomes


def test_model_versions_are_never_pooled():
    df = pd.concat([_outcomes(5, version="1"), _outcomes(5, version="2", seed=1)])
    out = rolling_metrics(df, window_days=3, min_outcomes=1)
    assert set(out["model_version"]) == {"1", "2"}
    assert (out["n_outcomes"] == 3 * 3).all()  # each point counts one model's rows only


def test_live_and_backfill_are_never_pooled():
    # Same model, same dates: in-sample backfill rows must not leak into the live series.
    live = _outcomes(5, source="live", seed=2)
    backfill = _outcomes(5, source="backfill", seed=3)
    out = rolling_metrics(pd.concat([live, backfill]), window_days=3, min_outcomes=1)
    assert set(out["source"]) == {"live", "backfill"}
    assert (out["n_outcomes"] == 3 * 3).all()  # each point counts one source's rows only
    alone = rolling_metrics(live, window_days=3, min_outcomes=1)
    mixed_live = out[out["source"] == "live"].reset_index(drop=True)
    assert np.allclose(mixed_live["qlike"], alone["qlike"])  # live numbers unaffected


def test_empty_input_gives_empty_frame_with_columns():
    empty = pd.DataFrame(
        columns=[
            "model_name",
            "model_version",
            "source",
            "as_of_date",
            "realized_vol",
            "predicted_vol",
        ]
    )
    out = rolling_metrics(empty, window_days=63, min_outcomes=1)
    assert out.empty
    assert {"metric_date", "source", "qlike", "n_outcomes"} <= set(out.columns)


def test_performance_config_loads_from_yaml():
    cfg = load_performance_config()
    assert cfg.rolling_window_days == 63
    assert cfg.min_outcomes > 0
    assert cfg.backfill_days > cfg.rolling_window_days  # enough history for a full window
