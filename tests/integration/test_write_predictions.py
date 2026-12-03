"""Integration tests for the batch predictions writer (build-plan Day 19).

Marked ``integration``: needs Postgres (features) and a Production model. The headline
guarantees: predictions are version-stamped, re-running is idempotent and keeps each
row's original ``created_at``, resolves_on is after the as-of date, a corrupt forecast is
rejected rather than written, and an in-sample date cannot be written as ``live``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from volatility_mlops.db.engine import get_engine
from volatility_mlops.flows.daily import upsert_prediction_frame, write_predictions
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
    assert row.resolves_on > row.as_of_date  # horizon matures in the future
    assert row.horizon_days == 21


def test_rerun_is_idempotent(engine, model_and_info):
    model, info = model_and_info
    write_predictions(engine, model, info)
    before = _count(engine, info["version"])
    write_predictions(engine, model, info)  # same day, same model version
    after = _count(engine, info["version"])
    assert after == before  # upsert overwrote, did not append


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
    # created_at is the audit trail: when the forecast was FIRST made. A re-run must not
    # move it forward (it used to be reset to now() on every upsert).
    model, info = model_and_info
    write_predictions(engine, model, info)
    first = _live_rows(engine, info["version"])
    write_predictions(engine, model, info)
    assert _live_rows(engine, info["version"]) == first


def test_in_sample_date_cannot_be_written_as_live(engine, model_and_info):
    model, info = model_and_info
    train_end = model_train_end(info)
    assert train_end is not None, "Production model lacks train_end; run make repair-train-end"
    before = _count(engine, info["version"])
    with pytest.raises(ValueError, match="in-sample"):
        write_predictions(engine, model, info, as_of_date=train_end)
    assert _count(engine, info["version"]) == before


def test_an_existing_live_row_cannot_be_relabelled(engine, model_and_info):
    # Re-writing a live prediction's key as "backfill" is rejected by the database
    # trigger (migration 0005), and the whole batch rolls back.
    model, info = model_and_info
    write_predictions(engine, model, info)
    row = _live_rows(engine, info["version"])[0]
    with engine.connect() as conn:
        key = conn.execute(
            text("SELECT ticker, as_of_date FROM predictions WHERE prediction_id = :id"),
            {"id": row.prediction_id},
        ).one()
    frame = pd.DataFrame(
        {"ticker": [key.ticker], "trade_date": [key.as_of_date], "predicted_vol": [0.2]}
    )
    with pytest.raises(IntegrityError, match="immutable"):
        upsert_prediction_frame(engine, frame, info, 21, source="backfill")
    assert _live_rows(engine, info["version"])[0] == row  # unchanged
