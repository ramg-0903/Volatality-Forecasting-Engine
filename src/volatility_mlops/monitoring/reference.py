"""The frozen drift baseline of a model: reference sample + calibration (section 10.2).

The reference is the *training distribution of the current Production model*, snapshotted
at registration and stored as MLflow artifacts on the model's run -- not a rolling recent
window. Drift is always measured against what the model actually learned from, so the
baseline travels with the model version and never moves once promoted.

Two artifacts under ``reference/`` on the model's run:

- ``reference_features.parquet`` -- a deterministic sample (at most ``MAX_REFERENCE_ROWS``)
  of the training rows: ``trade_date``, the model's input features, and ``predicted_vol``
  (the model's own forecasts on those rows, for prediction drift).
- ``drift_calibration.json`` -- the per-column thresholds learned from normal training
  history (see ``calibration.py``).

Both are written once, at registration (``registry.register_pipeline``), from the exact
panel the model was trained on, and only ever read afterwards. A model without them is an
error, never silently rebuilt: rebuilding later would use today's data, not the model's.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.models.tracking import configure_mlflow
from volatility_mlops.monitoring.calibration import (
    PREDICTION_COLUMN,
    DriftCalibration,
    calibrate_drift,
)
from volatility_mlops.monitoring.psi import DriftConfig, load_drift_config

REFERENCE_DIRNAME = "reference"
REFERENCE_FILENAME = "reference_features.parquet"
CALIBRATION_FILENAME = "drift_calibration.json"

# A few thousand rows capture the training distribution and keep the artifact small and
# the Evidently render fast; the full panel is ~117k rows across the universe.
MAX_REFERENCE_ROWS = 5000
_SAMPLE_SEED = 0

PredictFn = Callable[[pd.DataFrame], np.ndarray]


def monitored_columns(feature_cols: list[str], config: DriftConfig) -> list[str]:
    """The model's features watched for drift, plus the forecast.

    Features whose contract group is in ``exclude_groups`` (calendar) are left out;
    features not in the contract are kept.
    """
    group = {f.name: f.group for f in load_feature_contract().features}
    kept = [c for c in feature_cols if group.get(c) not in config.exclude_groups]
    return [*kept, PREDICTION_COLUMN]


def sample_reference(panel: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Deterministic uniform sample (at most ``MAX_REFERENCE_ROWS``) of the training rows."""
    rows = panel[["trade_date", *feature_cols]]
    if len(rows) > MAX_REFERENCE_ROWS:
        rows = rows.sample(n=MAX_REFERENCE_ROWS, random_state=_SAMPLE_SEED)
    return rows.sort_values("trade_date").reset_index(drop=True)


def build_drift_baseline(
    panel: pd.DataFrame,
    feature_cols: list[str],
    predict: PredictFn,
) -> tuple[pd.DataFrame, DriftCalibration]:
    """Build a model's drift baseline from its labelled training panel.

    Args:
        panel: The model's training rows (``trade_date`` plus ``feature_cols``).
        feature_cols: The model's input features.
        predict: Feature rows -> annualized vol levels (the model's forecasts).

    Returns:
        ``(reference, calibration)``; the reference includes ``predicted_vol``.
    """
    cfg = load_drift_config()
    columns = monitored_columns(feature_cols, cfg)
    ref = sample_reference(panel, feature_cols)
    ref = ref.assign(**{PREDICTION_COLUMN: predict(ref[feature_cols])})
    history = panel[["trade_date", *feature_cols]].assign(
        **{PREDICTION_COLUMN: predict(panel[feature_cols])}
    )
    return ref, calibrate_drift(history, ref, columns, cfg)


def _log(write: Callable[[Path], object], filename: str, run_id: str | None) -> None:
    """Write ``filename`` with ``write`` into a temp dir and log it under ``reference/``."""
    with tempfile.TemporaryDirectory(prefix="vfro-ref-") as tmp:
        path = Path(tmp) / filename
        write(path)
        if run_id is not None:
            MlflowClient().log_artifact(run_id, str(path), artifact_path=REFERENCE_DIRNAME)
        else:
            mlflow.log_artifact(str(path), artifact_path=REFERENCE_DIRNAME)


def log_reference_sample(reference: pd.DataFrame, run_id: str | None = None) -> None:
    """Log the reference sample parquet on ``run_id`` (or the active run)."""
    _log(lambda p: reference.to_parquet(p, index=False), REFERENCE_FILENAME, run_id)


def log_calibration(calibration: DriftCalibration, run_id: str | None = None) -> None:
    """Log the drift calibration JSON on ``run_id`` (or the active run)."""
    _log(
        lambda p: p.write_text(json.dumps(calibration.to_dict(), indent=2)),
        CALIBRATION_FILENAME,
        run_id,
    )


def download_reference_artifact(run_id: str, filename: str) -> str | None:
    """Local path of an artifact under ``reference/``, or ``None`` if it is absent.

    Presence is checked by listing first (asking MLflow to download a missing artifact
    makes it retry with backoff for minutes). A failed download of a listed artifact
    raises -- it must never be mistaken for "absent".
    """
    listed = {Path(a.path).name for a in MlflowClient().list_artifacts(run_id, REFERENCE_DIRNAME)}
    if filename not in listed:
        return None
    return str(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=f"{REFERENCE_DIRNAME}/{filename}"
        )
    )


def load_drift_baseline(info: dict[str, Any]) -> tuple[pd.DataFrame, DriftCalibration]:
    """Load a model's frozen reference sample and drift calibration from its run.

    Args:
        info: Registry metadata of the model; must carry ``run_id``.

    Returns:
        ``(reference, calibration)``; the reference includes ``predicted_vol``.

    Raises:
        ValueError: If ``info`` has no ``run_id`` or the run has no drift baseline (the
            model was registered without ``reference_features``).
    """
    configure_mlflow()
    run_id = info.get("run_id")
    if not run_id:
        raise ValueError("cannot load a drift baseline without the model's run_id")
    ref_path = download_reference_artifact(run_id, REFERENCE_FILENAME)
    cal_path = download_reference_artifact(run_id, CALIBRATION_FILENAME)
    if ref_path is None or cal_path is None:
        raise ValueError(
            f"model {info.get('name')} v{info.get('version')} has no drift baseline under "
            f"{REFERENCE_DIRNAME}/ on run {run_id}; register it with reference_features"
        )
    calibration = DriftCalibration.from_dict(json.loads(Path(cal_path).read_text()))
    return pd.read_parquet(ref_path), calibration
