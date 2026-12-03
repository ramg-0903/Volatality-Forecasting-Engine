"""Integration tests for the batch predictions writer (build-plan Day 19).

Marked ``integration``: needs Postgres (features) and a Production model. The headline
guarantees: predictions are version-stamped, re-running is idempotent and keeps each
row's original ``created_at``, a corrupt forecast is rejected rather than written, an
in-sample date cannot be written as ``live``, an issued live forecast is never changed,
a forecast is keyed by model name, version and source (live and backfill rows for one
date coexist), and a ticker missing from the latest date is reported rather than given a
forecast from an older row. Rows written here are undone by the session restore in
``conftest.py``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.flows.daily import upsert_prediction_frame, write_predictions
from volatility_mlops.ingestion.universe import load_universe
from volatility_mlops.models.registry import (
    get_production_info,
    load_production_model,
    model_train_end,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture(scope="module")
def model_and_info():
    info = get_production_info()
    if not info:
        pytest.skip("no Production model registered; run `make register` first")
    return load_production_model(), info


def _count(engine, version) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT count(*) FROM predictions WHERE model_version = :v"), {"v": str(version)}
        ).scalar_one()


def test_writes_version_stamped_rows(engine, model_and_info):
    model, info = model_and_info
    n = write_predictions(engine, model, info)
    assert n > 0
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT model_name, model_version, model_stage, predicted_vol, "
                "as_of_date, resolves_on, horizon_days FROM predictions "
                "WHERE model_version = :v ORDER BY as_of_date DESC LIMIT 1"
            ),
            {"v": str(info["version"])},
        ).one()
    assert row.model_name == info["name"]
    assert row.model_version == str(info["version"])
    assert float(row.predicted_vol) > 0.0  # vols are strictly positive
    assert row.resolves_on > row.as_of_date
    assert row.horizon_days == 21


def test_missing_stamp_is_refused(engine, model_and_info):
    model, _ = model_and_info
    with pytest.raises(ValueError, match="stamp"):
        write_predictions(engine, model, {"name": "", "version": None})


def test_corrupt_forecast_is_rejected(engine, model_and_info):
    _, info = model_and_info

    class _BadModel:
        def predict(self, x):
            out = np.ones(len(x))
            out[0] = -1.0  # a non-positive vol = corruption
            return out

    before = _count(engine, info["version"])
    with pytest.raises(ValueError, match="non-finite or non-positive"):
        write_predictions(engine, _BadModel(), info)
    assert _count(engine, info["version"]) == before  # nothing was written


def _live_rows(engine, version):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT prediction_id, created_at, source FROM predictions "
                "WHERE model_version = :v AND source = 'live' ORDER BY prediction_id"
            ),
            {"v": str(version)},
        ).all()


def test_rerun_keeps_the_original_created_at(engine, model_and_info):
    # created_at records when the forecast was FIRST made; a re-run must neither move it
    # nor add rows.
    model, info = model_and_info
    write_predictions(engine, model, info)
    first = _live_rows(engine, info["version"])
    write_predictions(engine, model, info)
    assert _live_rows(engine, info["version"]) == first


def test_in_sample_date_cannot_be_written_as_live(engine, model_and_info):
    model, info = model_and_info
    train_end = model_train_end(info)
    assert train_end is not None, "Production model has no train_end tag"
    before = _count(engine, info["version"])
    with pytest.raises(ValueError, match="in-sample"):
        write_predictions(engine, model, info, as_of_date=train_end)
    assert _count(engine, info["version"]) == before


def test_an_issued_live_forecast_cannot_be_changed(engine, model_and_info):
    # What the model said at a close is a record: a later re-run with different numbers
    # (e.g. after a feature correction) is refused and the stored forecast is untouched.
    model, info = model_and_info
    write_predictions(engine, model, info)
    with engine.connect() as conn:
        key = conn.execute(
            text(
                "SELECT ticker, as_of_date, predicted_vol FROM predictions "
                "WHERE model_name = :m AND model_version = :v AND source = 'live' "
                "ORDER BY as_of_date DESC, ticker LIMIT 1"
            ),
            {"m": info["name"], "v": str(info["version"])},
        ).one()
    frame = pd.DataFrame(
        {
            "ticker": [key.ticker],
            "trade_date": [key.as_of_date],
            "predicted_vol": [float(key.predicted_vol) * 1.1],
        }
    )
    with pytest.raises(ValueError, match="never rewritten"):
        upsert_prediction_frame(engine, frame, info, source="live")
    with engine.connect() as conn:
        stored = conn.execute(
            text(
                "SELECT predicted_vol FROM predictions WHERE ticker = :t AND as_of_date = :d "
                "AND model_name = :m AND model_version = :v AND source = 'live'"
            ),
            {"t": key.ticker, "d": key.as_of_date, "m": info["name"], "v": str(info["version"])},
        ).scalar_one()
    assert stored == key.predicted_vol


def test_a_rerun_never_rewrites_an_issued_live_forecast(engine, model_and_info):
    # Within rounding noise the re-run is accepted, but the stored record is kept
    # byte-for-byte: the database never updates a live row.
    model, info = model_and_info
    write_predictions(engine, model, info)
    query = text(
        "SELECT ticker, as_of_date, predicted_vol FROM predictions "
        "WHERE model_name = :m AND model_version = :v AND source = 'live' "
        "ORDER BY as_of_date DESC, ticker LIMIT 1"
    )
    params = {"m": info["name"], "v": str(info["version"])}
    with engine.connect() as conn:
        key = conn.execute(query, params).one()
    noisy = float(key.predicted_vol) * (1 + 1e-8)
    frame = pd.DataFrame(
        {"ticker": [key.ticker], "trade_date": [key.as_of_date], "predicted_vol": [noisy]}
    )
    upsert_prediction_frame(engine, frame, info, source="live")
    with engine.connect() as conn:
        assert conn.execute(query, params).one().predicted_vol == key.predicted_vol


def test_live_and_backfill_rows_for_one_date_coexist(engine, model_and_info):
    # Once a live date matures, the backfill demo also forecasts it: that must add a
    # separate backfill row, never overwrite (or collide with) the live one.
    model, info = model_and_info
    write_predictions(engine, model, info)
    live = _live_rows(engine, info["version"])
    with engine.connect() as conn:
        key = conn.execute(
            text("SELECT ticker, as_of_date FROM predictions WHERE prediction_id = :id"),
            {"id": live[0].prediction_id},
        ).one()
    frame = pd.DataFrame(
        {"ticker": [key.ticker], "trade_date": [key.as_of_date], "predicted_vol": [0.2]}
    )
    upsert_prediction_frame(engine, frame, info, source="backfill")
    with engine.connect() as conn:
        sources = (
            conn.execute(
                text(
                    "SELECT source FROM predictions WHERE ticker = :t AND as_of_date = :d "
                    "AND model_name = :m AND model_version = :v ORDER BY source"
                ),
                {
                    "t": key.ticker,
                    "d": key.as_of_date,
                    "m": info["name"],
                    "v": str(info["version"]),
                },
            )
            .scalars()
            .all()
        )
    assert sources == ["backfill", "live"]
    assert _live_rows(engine, info["version"]) == live  # live rows untouched


def test_same_version_of_two_different_models_does_not_collide(engine, model_and_info):
    # Two model names that both reach "version 1" must keep separate rows (the old key
    # omitted model_name, so the second write overwrote the first).
    model, info = model_and_info
    write_predictions(engine, model, info)
    with engine.connect() as conn:
        key = conn.execute(
            text(
                "SELECT ticker, as_of_date, predicted_vol FROM predictions "
                "WHERE model_name = :m AND model_version = :v AND source = 'live' LIMIT 1"
            ),
            {"m": info["name"], "v": str(info["version"])},
        ).one()
    other = {**info, "name": "collision-test-model"}
    frame = pd.DataFrame(
        {"ticker": [key.ticker], "trade_date": [key.as_of_date], "predicted_vol": [0.123]}
    )
    try:
        upsert_prediction_frame(engine, frame, other, source="backfill")
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT model_name, predicted_vol FROM predictions "
                    "WHERE ticker = :t AND as_of_date = :d AND model_version = :v"
                ),
                {"t": key.ticker, "d": key.as_of_date, "v": str(info["version"])},
            ).all()
        by_name = {r.model_name: float(r.predicted_vol) for r in rows}
        assert by_name[info["name"]] == pytest.approx(float(key.predicted_vol))  # untouched
        assert by_name["collision-test-model"] == pytest.approx(0.123)
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM predictions WHERE model_name = 'collision-test-model'"))


def test_a_ticker_missing_on_the_latest_date_is_reported_not_backfilled(
    engine, model_and_info, caplog
):
    # Remove one real ticker's row on the latest date (restored afterwards). The old
    # query (DISTINCT ON ticker) silently forecast that ticker from its previous row;
    # now it gets no forecast, is named in a warning, and the others are still written.
    model, info = model_and_info
    with engine.connect() as conn:
        latest = conn.execute(text("SELECT max(trade_date) FROM features")).scalar_one()
    ticker = load_universe().members[0].ticker
    saved = pd.read_sql(
        text("SELECT * FROM features WHERE ticker = :t AND trade_date = :d"),
        engine,
        params={"t": ticker, "d": latest},
    )
    assert len(saved) == 1
    try:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM features WHERE ticker = :t AND trade_date = :d"),
                {"t": ticker, "d": latest},
            )
        with caplog.at_level(logging.WARNING, logger="volatility_mlops.flows.daily"):
            n = write_predictions(engine, model, info)
        assert n == len(load_universe().members) - 1
        assert ticker in caplog.text and str(latest) in caplog.text
    finally:
        saved.to_sql("features", engine, if_exists="append", index=False)
    with engine.connect() as conn:
        restored = conn.execute(
            text("SELECT count(*) FROM features WHERE ticker = :t AND trade_date = :d"),
            {"t": ticker, "d": latest},
        ).scalar_one()
    assert restored == 1
