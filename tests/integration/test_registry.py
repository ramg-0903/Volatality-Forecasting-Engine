"""Integration test for the registry: register -> promote -> load-by-stage -> predict.

Marked ``integration`` (needs the MLflow server). Uses a throwaway registered model
name and deletes it -- and the MLflow runs its versions were logged in -- on teardown, so
the real registry and the tracking UI stay clean.
"""

import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from volatility_mlops.models.pipeline import build_pipeline
from volatility_mlops.models.registry import (
    get_production_info,
    load_production_model,
    register_pipeline,
)
from volatility_mlops.models.tracking import configure_mlflow

pytestmark = pytest.mark.integration

TEST_MODEL = "test-volatility-challenger"


def _delete_test_model() -> None:
    configure_mlflow()
    client = MlflowClient()
    with contextlib.suppress(Exception):  # absent model is fine
        run_ids = {v.run_id for v in client.search_model_versions(f"name='{TEST_MODEL}'")}
        client.delete_registered_model(TEST_MODEL)
        for run_id in run_ids:
            client.delete_run(run_id)


@pytest.fixture(autouse=True)
def _clean_registry():
    _delete_test_model()
    yield
    _delete_test_model()


def test_register_promote_load_and_predict_by_stage():
    cols = ["f1", "f2"]
    rng = np.random.default_rng(0)
    x = pd.DataFrame({c: rng.normal(0, 1, 200) for c in cols})
    y = np.log(np.abs(rng.normal(0.2, 0.05, 200)) + 0.01)  # log-vol target
    pipeline = build_pipeline({"max_iter": 30}).fit(x, y)

    version = register_pipeline(pipeline, cols, x.head(5), TEST_MODEL, {"test": 1})
    assert version >= 1

    info = get_production_info(TEST_MODEL)
    assert info["stage"] == "Production"
    assert info["version"] == str(version)

    # Load strictly by stage (the serving rule) and predict vol levels.
    model = load_production_model(TEST_MODEL)
    preds = np.asarray(model.predict(x.head(5)))
    assert preds.shape == (5,)
    assert np.all(preds > 0)  # exponentiated -> positive vol levels


def test_registration_attaches_a_capped_reference_and_calibration():
    import json

    import mlflow

    from volatility_mlops.monitoring.calibration import PREDICTION_COLUMN
    from volatility_mlops.monitoring.reference import MAX_REFERENCE_ROWS

    cols = ["f1", "f2", "month"]  # "month" is a calendar feature: excluded from drift
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=300).date
    panel = pd.DataFrame(
        {
            "trade_date": np.repeat(dates, 20),  # 6000 rows > the 5000-row cap
            "f1": rng.normal(0, 1, 6000),
            "f2": rng.normal(0, 1, 6000),
            "month": np.tile(np.arange(1, 13), 500),
        }
    )
    y = np.log(np.abs(rng.normal(0.2, 0.05, 6000)) + 0.01)
    pipeline = build_pipeline({"max_iter": 30}).fit(panel[cols], y)

    register_pipeline(
        pipeline, cols, panel.head(5), TEST_MODEL, {"test": 1}, reference_features=panel
    )
    run_id = get_production_info(TEST_MODEL)["run_id"]
    ref = pd.read_parquet(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="reference/reference_features.parquet"
        )
    )
    cal_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="reference/drift_calibration.json"
    )
    cal = json.loads(Path(cal_path).read_text())
    assert len(ref) == MAX_REFERENCE_ROWS  # capped on the registration path too
    assert PREDICTION_COLUMN in ref.columns
    assert cal["monitored_columns"] == ["f1", "f2", PREDICTION_COLUMN]  # month excluded
    assert cal["train_start"] == str(dates[0])
    assert cal["train_end"] == str(dates[-1])
    # The version is stamped with its training end, which gates live predictions.
    assert get_production_info(TEST_MODEL)["tags"]["train_end"] == str(dates[-1])
