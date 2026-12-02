"""The frozen drift reference window (build-plan section 10.2).

The reference is the *training distribution of the current Production model*, snapshotted
at promotion time and stored as an MLflow artifact on the model's run -- not a rolling
recent window. Drift is always measured against what the model actually learned from, so
the reference must travel with the model version and never move once promoted.

New models snapshot their reference during registration (see ``registry.register_pipeline``).
A model promoted before this existed is backfilled on first use: because the training data
is frozen, the reference is reconstructed from the current labelled panel and logged to the
model's run, after which it is immutable like any other.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sqlalchemy.engine import Engine

from volatility_mlops.models.evaluate import load_labeled_panel
from volatility_mlops.models.tracking import configure_mlflow

log = logging.getLogger(__name__)

REFERENCE_DIRNAME = "reference"
REFERENCE_FILENAME = "reference_features.parquet"
REFERENCE_ARTIFACT_PATH = f"{REFERENCE_DIRNAME}/{REFERENCE_FILENAME}"

# A few thousand rows capture the training distribution for PSI and keep the artifact
# small and the Evidently render fast; the full panel is ~100k rows across the universe.
MAX_REFERENCE_ROWS = 5000
_SAMPLE_SEED = 0


def build_reference_sample(
    engine: Engine, feature_cols: list[str], max_rows: int = MAX_REFERENCE_ROWS
) -> pd.DataFrame:
    """Build the reference sample: the labelled training feature rows, with their dates.

    The full labelled panel is ~100k rows; a deterministic uniform sample of at most
    ``max_rows`` preserves the per-feature distribution PSI needs while keeping the
    stored artifact and the Evidently report small and fast.
    """
    panel = load_labeled_panel(engine, feature_cols)[["trade_date", *feature_cols]]
    if len(panel) > max_rows:
        panel = panel.sample(n=max_rows, random_state=_SAMPLE_SEED)
    return panel.sort_values("trade_date").reset_index(drop=True)


def write_reference_parquet(df: pd.DataFrame) -> Path:
    """Write the reference sample to a temp parquet and return its path."""
    path = Path(tempfile.mkdtemp(prefix="vfro-ref-")) / REFERENCE_FILENAME
    df.to_parquet(path, index=False)
    return path


def log_reference_artifact(df: pd.DataFrame, run_id: str | None = None) -> None:
    """Log the reference parquet under ``reference/`` on the given run (or the active run)."""
    path = write_reference_parquet(df)
    if run_id is not None:
        MlflowClient().log_artifact(run_id, str(path), artifact_path=REFERENCE_DIRNAME)
    else:
        mlflow.log_artifact(str(path), artifact_path=REFERENCE_DIRNAME)


def _download_reference(run_id: str) -> pd.DataFrame | None:
    """Download and read the reference parquet for ``run_id``, or ``None`` if absent."""
    try:
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=REFERENCE_ARTIFACT_PATH
        )
    except Exception:  # noqa: BLE001 -- a missing artifact just means "not snapshotted yet"
        return None
    return pd.read_parquet(local)


def load_reference(engine: Engine, info: dict[str, Any], feature_cols: list[str]) -> pd.DataFrame:
    """Load the Production model's frozen reference, backfilling it once if absent.

    Args:
        engine: Application-database engine (used only for a backfill).
        info: Registry metadata of the Production model; must carry ``run_id``.
        feature_cols: The feature columns the reference must contain.

    Returns:
        The reference feature sample (``trade_date`` plus the feature columns).

    Raises:
        ValueError: If ``info`` has no ``run_id`` to attach/read the reference from.
    """
    configure_mlflow()
    run_id = info.get("run_id")
    if not run_id:
        raise ValueError("cannot load a drift reference without the model's run_id")

    existing = _download_reference(run_id)
    if existing is not None:
        return existing

    # Backfill: reconstruct from the (frozen) training data and attach it to the run.
    log.warning("no drift reference on run %s; backfilling from the labelled panel", run_id)
    df = build_reference_sample(engine, feature_cols)
    log_reference_artifact(df, run_id=run_id)
    return df
