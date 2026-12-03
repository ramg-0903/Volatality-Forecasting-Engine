"""Unit tests for the shared prediction writer's validation (Day 19 + Day 23).

``upsert_prediction_frame`` is the one write path for both live (daily flow) and
backfilled predictions. Every check here fires *before* the database is touched, so the
engine is never used (``None`` would fail loudly if it were). Includes the out-of-sample
gate: a forecast may only be labelled ``live`` if the model had not yet seen its period.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from volatility_mlops.flows.daily import _require_out_of_sample, upsert_prediction_frame
from volatility_mlops.models.registry import model_train_end

# Trained on labels through 2026-06-01. Its last label covers the next 21 NYSE sessions
# (Juneteenth, Fri Jun 19, is skipped), i.e. through 2026-07-01: the first as-of date a
# live forecast can use.
TRAIN_END = "2026-06-01"
INFO = {
    "name": "volatility-challenger",
    "version": "1",
    "stage": "Production",
    "tags": {"train_end": TRAIN_END},
}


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


# --- live forecasts must be out of sample ---------------------------------------------


def test_train_end_is_read_from_the_version_tag():
    assert model_train_end(INFO) == date(2026, 6, 1)
    assert model_train_end({"name": "m", "version": "1"}) is None


def test_live_write_without_train_end_is_refused():
    untagged = {k: v for k, v in INFO.items() if k != "tags"}
    with pytest.raises(ValueError, match="train_end"):
        upsert_prediction_frame(None, _frame([0.2]), untagged, 21)  # type: ignore[arg-type]


def test_live_write_inside_the_training_period_is_refused():
    # _frame's as-of date (2026-08-03) is after TRAIN_END, so move the model's train_end
    # past it: the forecast is now in-sample and cannot be called live.
    later = {**INFO, "tags": {"train_end": "2026-08-10"}}
    with pytest.raises(ValueError, match="in-sample"):
        upsert_prediction_frame(None, _frame([0.2]), later, 21)  # type: ignore[arg-type]


def test_in_sample_dates_may_be_written_as_backfill():
    # Same in-sample batch, labelled honestly: passes every check and reaches the write
    # (which fails only because there is no database here).
    later = {**INFO, "tags": {"train_end": "2026-08-10"}}
    with pytest.raises(AttributeError):
        upsert_prediction_frame(None, _frame([0.2]), later, 21, source="backfill")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("as_of", "allowed"),
    [
        (date(2026, 6, 29), False),  # 19 sessions after train_end: overlaps the last label
        (date(2026, 6, 30), False),  # 20 sessions: still overlaps by one day
        (date(2026, 7, 1), True),  # 21 sessions: the first out-of-sample date
        (date(2026, 7, 2), True),
    ],
)
def test_out_of_sample_boundary_is_exactly_one_horizon_after_train_end(as_of, allowed):
    if allowed:
        _require_out_of_sample([as_of], INFO, 21)
    else:
        with pytest.raises(ValueError, match="in-sample"):
            _require_out_of_sample([as_of], INFO, 21)
