"""Unit tests for the shared prediction writer's validation (Day 19 + Day 23).

``upsert_prediction_frame`` is the one write path for both live (daily flow) and
backfilled predictions. Validation failures fire before any write; ``None`` is passed as
the engine where no database access may happen at all, and a small fake engine where a
batch should pass (it records the rows written and answers "is this outcome known?").
Includes the live gates: a ``live`` forecast must be out of sample for the model and
made before its outcome was known.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from types import SimpleNamespace
from typing import Any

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


class _FakeEngine:
    """Records upserted rows and answers the two live-write lookups.

    ``known``: (ticker, date) pairs whose outcome is already in features.
    ``issued``: (ticker, date, predicted_vol) live forecasts already stored.
    """

    def __init__(
        self,
        known: list[tuple[str, date]] | None = None,
        issued: list[tuple[str, date, float]] | None = None,
    ) -> None:
        self.known = known or []
        self.issued = issued or []
        self.written: list[dict[str, Any]] = []

    @contextmanager
    def connect(self) -> Iterator[_FakeEngine]:
        yield self

    begin = connect

    def execute(self, stmt: Any, params: Any) -> SimpleNamespace:
        if isinstance(params, list):  # the upsert: a batch of rows
            self.written.extend(params)
        rows = self.issued if "FROM predictions" in str(stmt) else self.known
        return SimpleNamespace(all=lambda: rows)


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="unknown prediction source"):
        upsert_prediction_frame(None, _frame([0.2]), INFO, source="replay")  # type: ignore[arg-type]


def test_missing_version_stamp_is_rejected():
    with pytest.raises(ValueError, match="stamp"):
        upsert_prediction_frame(None, _frame([0.2]), {"name": "m"})  # type: ignore[arg-type]


def test_non_positive_forecast_is_rejected():
    with pytest.raises(ValueError, match="non-positive"):
        upsert_prediction_frame(None, _frame([0.2, 0.0]), INFO, source="backfill")  # type: ignore[arg-type]


def test_duplicate_key_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        upsert_prediction_frame(None, _frame([0.2, 0.3], ["AAPL", "AAPL"]), INFO)  # type: ignore[arg-type]


def test_empty_frame_writes_nothing():
    assert upsert_prediction_frame(None, _frame([]), INFO) == 0  # type: ignore[arg-type]


def test_as_of_date_must_be_a_trading_day():
    frame = _frame([0.2]).assign(trade_date=date(2025, 11, 27))  # Thanksgiving
    with pytest.raises(ValueError, match="not NYSE trading days"):
        upsert_prediction_frame(None, frame, INFO)  # type: ignore[arg-type]


# --- live forecasts must be out of sample ---------------------------------------------


def test_train_end_is_read_from_the_version_tag():
    assert model_train_end(INFO) == date(2026, 6, 1)
    assert model_train_end({"name": "m", "version": "1"}) is None


def test_live_write_without_train_end_is_refused():
    untagged = {k: v for k, v in INFO.items() if k != "tags"}
    with pytest.raises(ValueError, match="train_end"):
        upsert_prediction_frame(None, _frame([0.2]), untagged)  # type: ignore[arg-type]


def test_live_write_inside_the_training_period_is_refused():
    # _frame's as-of date (2026-08-03) is after TRAIN_END, so move the model's train_end
    # past it: the forecast is now in-sample and cannot be called live.
    later = {**INFO, "tags": {"train_end": "2026-08-10"}}
    with pytest.raises(ValueError, match="in-sample"):
        upsert_prediction_frame(None, _frame([0.2]), later)  # type: ignore[arg-type]


def test_in_sample_dates_may_be_written_as_backfill():
    # Same in-sample batch, labelled honestly: passes every check and is written.
    later = {**INFO, "tags": {"train_end": "2026-08-10"}}
    engine = _FakeEngine()
    assert upsert_prediction_frame(engine, _frame([0.2]), later, source="backfill") == 1  # type: ignore[arg-type]
    assert [r["source"] for r in engine.written] == ["backfill"]


def test_live_write_is_written_when_out_of_sample_and_unresolved():
    engine = _FakeEngine()
    assert upsert_prediction_frame(engine, _frame([0.2, 0.3]), INFO) == 2  # type: ignore[arg-type]
    assert {r["source"] for r in engine.written} == {"live"}
    assert {r["resolves"] for r in engine.written} == {date(2026, 9, 1)}  # 21 sessions on


def test_live_write_whose_outcome_is_already_known_is_refused():
    # Out of sample for the model, but the realized outcome is already in the data
    # (e.g. --date on an old date): that is hindsight, not a live forecast.
    engine = _FakeEngine(known=[("T1", date(2026, 8, 3))])
    with pytest.raises(ValueError, match="already known"):
        upsert_prediction_frame(engine, _frame([0.2, 0.3]), INFO)  # type: ignore[arg-type]
    assert engine.written == []


def test_an_issued_live_forecast_is_never_changed():
    # T0 was already issued at 0.2 on this date; a re-run that now says 0.25 (e.g. after
    # a feature correction) must not rewrite the record of what the model said.
    engine = _FakeEngine(issued=[("T0", date(2026, 8, 3), 0.2)])
    with pytest.raises(ValueError, match="never rewritten"):
        upsert_prediction_frame(engine, _frame([0.25, 0.3]), INFO)  # type: ignore[arg-type]
    assert engine.written == []


def test_an_identical_live_rerun_is_allowed():
    engine = _FakeEngine(issued=[("T0", date(2026, 8, 3), 0.2), ("T1", date(2026, 8, 3), 0.3)])
    assert upsert_prediction_frame(engine, _frame([0.2, 0.3]), INFO) == 2  # type: ignore[arg-type]


def test_a_live_rerun_within_rounding_noise_is_allowed():
    # Re-adjusted prices are re-rounded, so a re-computed forecast can differ in the 8th
    # digit. That is the same forecast, not a change (the database keeps the issued value).
    engine = _FakeEngine(issued=[("T0", date(2026, 8, 3), 0.2)])
    assert upsert_prediction_frame(engine, _frame([0.2 * (1 + 1e-8)]), INFO) == 1  # type: ignore[arg-type]


def test_a_backfill_row_may_be_recomputed():
    # Backfill rows are demo rows, regenerated after the fact by design; only live is frozen.
    engine = _FakeEngine(issued=[("T0", date(2026, 8, 3), 0.2)])
    later = {**INFO, "tags": {"train_end": "2026-08-10"}}
    assert upsert_prediction_frame(engine, _frame([0.25]), later, source="backfill") == 1  # type: ignore[arg-type]


def test_resolves_on_is_one_label_horizon_after_the_as_of_date():
    engine = _FakeEngine()
    upsert_prediction_frame(engine, _frame([0.2]), INFO)  # type: ignore[arg-type]
    assert [(r["horizon"], r["resolves"]) for r in engine.written] == [(21, date(2026, 9, 1))]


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
        _require_out_of_sample([as_of], INFO)
    else:
        with pytest.raises(ValueError, match="in-sample"):
            _require_out_of_sample([as_of], INFO)


def test_the_daily_ingest_checks_for_readjusted_history(monkeypatch):
    # The daily flow re-ingests only a few sessions; without history_start a dividend or
    # split would leave a fake jump at the seam (ingestion/ohlcv.py). No DB, no network.
    from volatility_mlops.flows import daily
    from volatility_mlops.ingestion.universe import load_universe

    calls = []
    monkeypatch.setattr(daily, "get_engine", lambda: None)
    monkeypatch.setattr(daily, "seed_dim_ticker", lambda engine, universe: None)
    monkeypatch.setattr(
        daily,
        "ingest_ohlcv",
        lambda *a, **kw: calls.append(kw) or SimpleNamespace(rows_written=0),
    )
    daily.ingest_prices.fn(date(2026, 9, 1), date(2026, 9, 9))
    assert calls == [{"history_start": load_universe().history_start}]
