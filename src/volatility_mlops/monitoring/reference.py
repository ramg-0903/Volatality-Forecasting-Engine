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

New models get both during registration (``registry.register_pipeline``). A model
registered before either existed is backfilled on first use: because the training data
is frozen, the baseline is rebuilt from the current labelled panel and logged to the
model's run, after which it is immutable like any other.
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sqlalchemy.engine import Engine

from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.models.evaluate import load_labeled_panel
from volatility_mlops.models.tracking import configure_mlflow
from volatility_mlops.monitoring.calibration import (
    PREDICTION_COLUMN,
    DriftCalibration,
    calibrate_drift,
)
from volatility_mlops.monitoring.psi import DriftConfig, load_drift_config

log = logging.getLogger(__name__)

REFERENCE_DIRNAME = "reference"
REFERENCE_FILENAME = "reference_features.parquet"
CALIBRATION_FILENAME = "drift_calibration.json"

# A few thousand rows capture the training distribution and keep the artifact small and
# the Evidently render fast; the full panel is ~117k rows across the universe.
MAX_REFERENCE_ROWS = 5000
_SAMPLE_SEED = 0

PredictFn = Callable[[pd.DataFrame], np.ndarray]


def monitored_columns(feature_cols: list[str], config: DriftConfig | None = None) -> list[str]:
    """The model's features watched for drift, plus the forecast.

    Features whose contract group is in ``exclude_groups`` (calendar) are left out;
    features not in the contract are kept.
    """
    cfg = config or load_drift_config()
    group = {f.name: f.group for f in load_feature_contract().features}
    kept = [c for c in feature_cols if group.get(c) not in cfg.exclude_groups]
    return [*kept, PREDICTION_COLUMN]


def sample_reference(
    panel: pd.DataFrame, feature_cols: list[str], max_rows: int = MAX_REFERENCE_ROWS
) -> pd.DataFrame:
    """Deterministic uniform sample (at most ``max_rows``) of the training rows (pure)."""
    rows = panel[["trade_date", *feature_cols]]
    if len(rows) > max_rows:
        rows = rows.sample(n=max_rows, random_state=_SAMPLE_SEED)
    return rows.sort_values("trade_date").reset_index(drop=True)


def build_drift_baseline(
    panel: pd.DataFrame,
    feature_cols: list[str],
    predict: PredictFn,
    reference: pd.DataFrame | None = None,
    config: DriftConfig | None = None,
) -> tuple[pd.DataFrame, DriftCalibration]:
    """Build a model's drift baseline from its labelled training panel.

    Args:
        panel: The model's training rows (``trade_date`` plus ``feature_cols``).
        feature_cols: The model's input features.
        predict: Feature rows -> annualized vol levels (the model's forecasts).
        reference: An existing reference sample to keep (backfill); sampled if omitted.
        config: Drift parameters; loaded from ``drift.yml`` if omitted.

    Returns:
        ``(reference, calibration)``; the reference includes ``predicted_vol``.
    """
    cfg = config or load_drift_config()
    columns = monitored_columns(feature_cols, cfg)
    ref = sample_reference(panel, feature_cols) if reference is None else reference
    ref = ref.assign(**{PREDICTION_COLUMN: predict(ref[feature_cols])})
    history = panel[["trade_date", *feature_cols]].assign(
        **{PREDICTION_COLUMN: predict(panel[feature_cols])}
    )
    return ref, calibrate_drift(history, ref, columns, cfg)


def _tempdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="vfro-ref-"))


def _log(path: Path, run_id: str | None) -> None:
    if run_id is not None:
        MlflowClient().log_artifact(run_id, str(path), artifact_path=REFERENCE_DIRNAME)
    else:
        mlflow.log_artifact(str(path), artifact_path=REFERENCE_DIRNAME)


def log_reference_sample(reference: pd.DataFrame, run_id: str | None = None) -> None:
    """Log the reference sample parquet on ``run_id`` (or the active run)."""
    path = _tempdir() / REFERENCE_FILENAME
    reference.to_parquet(path, index=False)
    _log(path, run_id)


def log_calibration(calibration: DriftCalibration, run_id: str | None = None) -> None:
    """Log the drift calibration JSON on ``run_id`` (or the active run)."""
    path = _tempdir() / CALIBRATION_FILENAME
    path.write_text(json.dumps(calibration.to_dict(), indent=2))
    _log(path, run_id)


def download_reference_artifact(run_id: str, filename: str) -> str | None:
    """Local path of an artifact under ``reference/``, or ``None`` if absent.

    Presence is checked by listing first: asking MLflow to download a missing artifact
    makes it retry with backoff for minutes before failing.
    """
    listed = {Path(a.path).name for a in MlflowClient().list_artifacts(run_id, REFERENCE_DIRNAME)}
    if filename not in listed:
        return None
    try:
        return str(
            mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=f"{REFERENCE_DIRNAME}/{filename}"
            )
        )
    except Exception:  # noqa: BLE001 -- a missing artifact just means "not snapshotted yet"
        return None


def load_drift_baseline(
    engine: Engine, info: dict[str, Any], predict: PredictFn, feature_cols: list[str]
) -> tuple[pd.DataFrame, DriftCalibration]:
    """Load a model's frozen reference and calibration, backfilling whichever is absent.

    Args:
        engine: Application-database engine (used only for a backfill).
        info: Registry metadata of the model; must carry ``run_id``.
        predict: The model's forecast function (vol levels), for ``predicted_vol``.
        feature_cols: The model's input features.

    Returns:
        ``(reference, calibration)``; the reference includes ``predicted_vol``.

    Raises:
        ValueError: If ``info`` has no ``run_id``.
    """
    configure_mlflow()
    run_id = info.get("run_id")
    if not run_id:
        raise ValueError("cannot load a drift baseline without the model's run_id")

    ref_path = download_reference_artifact(run_id, REFERENCE_FILENAME)
    cal_path = download_reference_artifact(run_id, CALIBRATION_FILENAME)
    reference = pd.read_parquet(ref_path) if ref_path else None
    if reference is not None and PREDICTION_COLUMN not in reference.columns:
        reference = reference.assign(**{PREDICTION_COLUMN: predict(reference[feature_cols])})

    if reference is not None and cal_path:
        try:
            return reference, DriftCalibration.from_dict(json.loads(Path(cal_path).read_text()))
        except (TypeError, KeyError):
            # Written by an older calibration format: recalibrate and overwrite it below.
            log.warning("drift calibration on run %s has an outdated format; recalibrating", run_id)

    # Backfill: rebuild from the (frozen) training data and attach to the model's run.
    log.warning("drift baseline incomplete on run %s; backfilling from the labelled panel", run_id)
    panel = load_labeled_panel(engine, feature_cols)
    keep = None if reference is None else reference[["trade_date", *feature_cols]]
    reference, calibration = build_drift_baseline(panel, feature_cols, predict, reference=keep)
    if ref_path is None:
        log_reference_sample(reference, run_id=run_id)
    log_calibration(calibration, run_id=run_id)
    return reference, calibration
