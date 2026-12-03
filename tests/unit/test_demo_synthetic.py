"""Unit tests for the drift demo's synthetic data (Day 24): it is the shock it claims."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from volatility_mlops.monitoring.demo import synthetic_macro, synthetic_ohlcv
from volatility_mlops.trading_calendar import add_trading_days, trading_days

START = date(2024, 1, 2)


def _history(n: int = 64, sigma: float = 0.01, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = [add_trading_days(START, i) for i in range(n)]
    rows = []
    for ticker in ("AAA", "BBB"):
        adj = 100 * np.exp(np.cumsum(rng.normal(0, sigma, n)))
        close = adj * 1.02
        rows += [
            {
                "ticker": ticker,
                "trade_date": d,
                "open": c,
                "high": c * 1.01,
                "low": c / 1.01,
                "close": c,
                "adj_close": a,
                "volume": 1000 + i,
            }
            for i, (d, a, c) in enumerate(zip(days, adj, close, strict=True))
        ]
    return pd.DataFrame(rows)


def _future(n: int) -> list[date]:
    last = add_trading_days(START, 63)
    return [add_trading_days(last, i) for i in range(1, n + 1)]


def _hist_sigma(h: pd.DataFrame) -> float:
    return float(np.diff(np.log(h["adj_close"])).std(ddof=1))


def test_vol_is_multiplied() -> None:
    """Over many synthetic days, realized vol is ~ multiplier x the history's."""
    history = _history()
    out = synthetic_ohlcv(history, _future(3000), multiplier=3.0, seed=1)
    for ticker, g in out.groupby("ticker"):
        base = _hist_sigma(history[history["ticker"] == ticker])
        ratio = np.diff(np.log(g["adj_close"].to_numpy())).std(ddof=1) / base
        assert ratio == pytest.approx(3.0, rel=0.05)


def _realistic_history(n: int = 64, sigma: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Opens at the previous close, wicks of ~0.5% beyond the open-close move."""
    rng = np.random.default_rng(seed)
    days = [add_trading_days(START, i) for i in range(n)]
    close = 100 * np.exp(np.cumsum(rng.normal(0, sigma, n)))
    opens = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "ticker": "AAA",
            "trade_date": days,
            "open": opens,
            "high": np.maximum(opens, close) * 1.005,
            "low": np.minimum(opens, close) / 1.005,
            "close": close,
            "adj_close": close,
            "volume": 1000 + np.arange(n),
        }
    )


def test_range_is_multiplied_not_double_counted() -> None:
    """The whole high-low range scales by ~the multiplier (the move is not counted twice)."""
    history = _realistic_history()
    out = synthetic_ohlcv(history, _future(3000), multiplier=3.0, seed=1)
    base = np.mean(np.log(history["high"] / history["low"]))
    ratio = np.mean(np.log(out["high"] / out["low"])) / base
    assert ratio == pytest.approx(3.0, rel=0.15)


def test_rows_are_valid_ohlcv() -> None:
    days = _future(21)
    out = synthetic_ohlcv(_history(), days, multiplier=3.0, seed=1)
    assert len(out) == 2 * 21
    assert set(out["trade_date"]) == set(days)
    assert (out[["open", "high", "low", "close", "adj_close"]] > 0).all().all()
    assert (out["low"] <= out[["open", "close"]].min(axis=1)).all()
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all()
    assert not out.duplicated(["ticker", "trade_date"]).any()
    assert (out["source"] == "synthetic-demo").all()


def test_continues_from_the_last_real_row() -> None:
    """Day one opens at the last real close; close/adj_close keeps its ratio."""
    history = _history()
    out = synthetic_ohlcv(history, _future(5), multiplier=3.0, seed=1)
    for ticker, g in out.groupby("ticker"):
        last = history[history["ticker"] == ticker].iloc[-1]
        assert g.iloc[0]["open"] == pytest.approx(last["close"], abs=1e-6)
        assert (g["open"].iloc[1:].to_numpy() == g["close"].iloc[:-1].to_numpy()).all()
        assert (g["close"] / g["adj_close"]).to_numpy() == pytest.approx(1.02, rel=1e-6)


def test_deterministic_for_a_seed() -> None:
    a = synthetic_ohlcv(_history(), _future(10), 3.0, seed=7)
    b = synthetic_ohlcv(_history(), _future(10), 3.0, seed=7)
    c = synthetic_ohlcv(_history(), _future(10), 3.0, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_dates_are_trading_sessions() -> None:
    days = _future(21)
    assert days == trading_days(days[0], days[-1])


def test_macro_scales_only_vix() -> None:
    days = _future(3)
    out = synthetic_macro({"VIXCLS": 16.0, "DGS10": 4.2, "DGS3MO": 4.0}, days, 3.0)
    by = out.groupby("series_id")["value"].unique()
    assert list(by["VIXCLS"]) == [48.0]
    assert list(by["DGS10"]) == [4.2] and list(by["DGS3MO"]) == [4.0]
    assert len(out) == 9


def test_volume_keeps_its_spread() -> None:
    """Volume varies (a constant would make the 21-day volume z-score 0/0)."""
    out = synthetic_ohlcv(_history(), _future(21), multiplier=3.0, seed=1)
    for _, g in out.groupby("ticker"):
        assert g["volume"].std() > 0
        assert (g["volume"] > 0).all()


def test_demo_url_swaps_only_the_database() -> None:
    from volatility_mlops.monitoring.demo import DEMO_DB, _demo_url

    url = _demo_url("postgresql+psycopg2://u:pw@localhost:5432/volatility")
    assert url == f"postgresql+psycopg2://u:pw@localhost:5432/{DEMO_DB}"
    with pytest.raises(RuntimeError, match="already points"):
        _demo_url(url)
