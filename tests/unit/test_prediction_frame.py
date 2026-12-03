"""Unit tests for the shared prediction writer's validation (Day 19 + Day 23).

``upsert_prediction_frame`` is the one write path for both live (daily flow) and
backfilled predictions. Every check here fires *before* the database is touched, so the
engine is never used (``None`` would fail loudly if it were).
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from volatility_mlops.flows.daily import upsert_prediction_frame

INFO = {"name": "volatility-challenger", "version": "1", "stage": "Production"}


def _frame(vols: list[float], tickers: list[str] | None = None) -> pd.DataFrame:
    tickers = tickers or [f"T{i}" for i in range(len(vols))]
    return pd.DataFrame({"ticker": tickers, "trade_date": date(2026, 8, 3), "predicted_vol": vols})


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="unknown prediction source"):
        upsert_prediction_frame(None, _frame([0.2]), INFO, 21, source="replay")  # type: ignore[arg-type]


def test_missing_version_stamp_is_rejected():
    with pytest.raises(ValueError, match="stamp"):
        upsert_prediction_frame(None, _frame([0.2]), {"name": "m"}, 21)  # type: ignore[arg-type]


def test_non_positive_forecast_is_rejected():
    with pytest.raises(ValueError, match="non-positive"):
        upsert_prediction_frame(None, _frame([0.2, 0.0]), INFO, 21, source="backfill")  # type: ignore[arg-type]


def test_duplicate_key_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        upsert_prediction_frame(None, _frame([0.2, 0.3], ["AAPL", "AAPL"]), INFO, 21)  # type: ignore[arg-type]


def test_empty_frame_writes_nothing():
    assert upsert_prediction_frame(None, _frame([]), INFO, 21) == 0  # type: ignore[arg-type]


def test_as_of_date_must_be_a_trading_day():
    frame = _frame([0.2]).assign(trade_date=date(2025, 11, 27))  # Thanksgiving
    with pytest.raises(ValueError, match="not NYSE trading days"):
        upsert_prediction_frame(None, frame, INFO, 21)  # type: ignore[arg-type]
