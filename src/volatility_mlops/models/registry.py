"""MLflow model registry wrapper (build-plan section 7.4 / Day 15).

Trains the production challenger on all labelled data, logs it as a self-contained
MLflow pyfunc model (24 features in -> annualized vol *level* out, with the log
transform encapsulated), registers it as a new version, and promotes that version
to the ``Production`` stage. The serving layer loads strictly by stage
(``models:/<name>/Production``), never from a file path (non-negotiable rule 6).

Run as a module to (re)register and promote the production model::

    python -m volatility_mlops.models.registry
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from mlflow.pyfunc import PyFuncModel, PythonModel
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.metrics.metrics import Metrics
from volatility_mlops.models.baselines import TARGET
from volatility_mlops.models.evaluate import evaluate_model, load_labeled_panel
from volatility_mlops.models.pipeline import build_pipeline, make_challenger
from volatility_mlops.models.tracking import configure_mlflow, git_sha, mean_metrics
from volatility_mlops.monitoring.reference import (
    build_drift_baseline,
    log_calibration,
    log_reference_sample,
)
from volatility_mlops.validation.splitter import load_validation_config, walk_forward_folds

# repo_root/src/volatility_mlops/models/registry.py -> parents[3] == repo root
MODEL_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "model.yml"
_EXPERIMENT = "volatility-registry"
# Environment override of model.yml's registered_model_name. Used by the drift-injection
# demo so it reads and writes a copy of the model, never the real registry entry.
MODEL_NAME_ENV = "REGISTERED_MODEL_NAME"
# Model-version tag: last labelled training trade_date (ISO), see model_train_end().
TRAIN_END_TAG = "train_end"
# Model-version tag: mean walk-forward validation MAE, see model_validation_mae().
VALIDATION_MAE_TAG = "validation_mae"


@dataclass(frozen=True)
class ModelConfig:
    """Production model configuration."""

    registered_model_name: str
    best_params: dict[str, Any]


def load_model_config(path: Path = MODEL_CONFIG_PATH) -> ModelConfig:
    """Load the registered model name and hyperparameters from ``model.yml``.

    ``REGISTERED_MODEL_NAME`` in the environment, when set, replaces the configured name
    (the drift demo points every step at its own copy of the model this way).
    """
    data = yaml.safe_load(path.read_text())
    return ModelConfig(
        registered_model_name=os.environ.get(MODEL_NAME_ENV) or data["registered_model_name"],
        best_params=dict(data["best_params"]),
    )


class VolatilityModel(PythonModel):
    """Pyfunc wrapper that turns the log-target pipeline into a vol-level model.

    The fitted sklearn pipeline predicts log volatility; this wrapper exponentiates
    so the registered model's contract is simply: feature rows in, annualized
    volatility levels out.
    """

    def __init__(self, pipeline: Pipeline, feature_cols: list[str]) -> None:
        self.pipeline = pipeline
        self.feature_cols = feature_cols

    def predict(self, context: Any, model_input: Any, params: Any = None) -> np.ndarray:  # noqa: ANN401, ARG002
        """Return annualized volatility levels for the input feature rows."""
        features = (
            model_input[self.feature_cols] if hasattr(model_input, "columns") else model_input
        )
        return np.exp(self.pipeline.predict(features))


def train_production_model(engine: Engine) -> tuple[Pipeline, list[str], pd.DataFrame]:
    """Fit the challenger on all labelled data; return the pipeline, columns, panel."""
    contract = load_feature_contract()
    feature_cols = contract.feature_names()
    panel = load_labeled_panel(engine, feature_cols)
    config = load_model_config()

    pipeline = build_pipeline(config.best_params)
    pipeline.fit(panel[feature_cols], np.log(panel[TARGET].to_numpy()))
    return pipeline, feature_cols, panel


def _latest_version(client: MlflowClient, name: str) -> str:
    """Return the highest version number registered under ``name``."""
    versions = client.search_model_versions(f"name='{name}'")
    return str(max(int(v.version) for v in versions))


def register_pipeline(
    pipeline: Pipeline,
    feature_cols: list[str],
    example: pd.DataFrame,
    model_name: str,
    params: dict[str, Any],
    stage: str = "Production",
    reference_features: pd.DataFrame | None = None,
    validation_metrics: Sequence[Metrics] | None = None,
) -> int:
    """Log a fitted pipeline as a pyfunc model, register it, and move it to ``stage``.

    Args:
        pipeline: A fitted log-target pipeline.
        feature_cols: The feature columns the model expects, in order.
        example: A few rows of features for the signature/input example.
        model_name: Registered model name.
        params: Parameters to log alongside the model.
        stage: Registry stage to transition the new version into. Defaults to
            ``"Production"`` (the manual Day-15 path); the weekly retrain flow passes
            ``"Staging"`` so the promotion gate decides whether it reaches Production.
        reference_features: The model's full labelled training panel. A capped sample of
            it (the frozen drift reference, build-plan section 10.2) and the drift
            thresholds calibrated on it are attached to this run, and its last
            ``trade_date`` is stamped on the version as the ``train_end`` tag (see
            :func:`model_train_end`). When omitted, none of this is recorded: the
            drift monitor refuses such a version (``load_drift_baseline`` raises) and live
            predictions are refused because there is no ``train_end``.
        validation_metrics: Per-fold walk-forward metrics of this configuration (the
            folds that justified registering it). Their means are logged on the run as
            ``validation_<metric>`` and the mean MAE is stamped on the version as the
            ``validation_mae`` tag: the yardstick the accuracy alerts compare the
            version's live rolling MAE against. When omitted, accuracy alerts report "no
            validation baseline" for this version.

    Returns:
        The registered version number now in ``stage``.
    """
    configure_mlflow()
    sample = example[feature_cols]
    predictions = np.exp(pipeline.predict(sample))
    signature = infer_signature(sample, predictions)

    model = VolatilityModel(pipeline, feature_cols)
    mlflow.set_experiment(_EXPERIMENT)
    with mlflow.start_run(run_name=f"register-{model_name}"):
        mlflow.set_tag("git_sha", git_sha())
        mlflow.log_params(params)
        mlflow.log_dict({"features": feature_cols}, "feature_list.json")
        if reference_features is not None:
            # Frozen drift baseline: a capped sample of the training distribution plus
            # the thresholds learned from it (monitoring/reference.py).
            reference, calibration = build_drift_baseline(
                reference_features, feature_cols, lambda rows: model.predict(None, rows)
            )
            log_reference_sample(reference)
            log_calibration(calibration)
        if validation_metrics:
            means = mean_metrics(validation_metrics)
            mlflow.log_metrics({f"validation_{k}": v for k, v in means.items()})
            mlflow.log_param("validation_folds", len(validation_metrics))
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=model,
            signature=signature,
            input_example=sample,
            registered_model_name=model_name,
            # Explicit requirements skip MLflow's slow pip-based environment inference.
            pip_requirements=["scikit-learn", "numpy", "pandas", "mlflow<3"],
        )

    client = MlflowClient()
    version = _latest_version(client, model_name)
    # Tag before the stage change, so a version is never in its stage without its tags.
    client.set_model_version_tag(model_name, version, "git_sha", git_sha())
    if reference_features is not None:
        train_end = pd.Timestamp(reference_features["trade_date"].max()).date()
        client.set_model_version_tag(model_name, version, TRAIN_END_TAG, train_end.isoformat())
    if validation_metrics:
        mae = mean_metrics(validation_metrics)["mae"]
        client.set_model_version_tag(model_name, version, VALIDATION_MAE_TAG, repr(mae))
    # Archive existing versions only when taking over Production; a new Staging
    # candidate must not disturb the live Production model.
    client.transition_model_version_stage(
        model_name, version, stage, archive_existing_versions=(stage == "Production")
    )
    return int(version)


def model_train_end(info: dict[str, Any]) -> date | None:
    """Last labelled ``trade_date`` the model version was trained on, or ``None``.

    Read from the version's ``train_end`` tag (set at registration). The training label
    of that row looks 21 trading days further ahead, so the model has seen realized
    volatility up to ``train_end`` + 21 sessions: a forecast made before then overlaps
    its own training data and is in-sample.
    """
    value = (info.get("tags") or {}).get(TRAIN_END_TAG)
    return date.fromisoformat(value) if value else None


def model_validation_mae(info: dict[str, Any]) -> float | None:
    """The version's validation MAE (annualized vol points), or ``None`` if unrecorded.

    Read from the ``validation_mae`` tag: the mean MAE over the walk-forward folds that
    validated this configuration. It is the yardstick the accuracy alerts compare the
    version's live rolling MAE against.
    """
    value = (info.get("tags") or {}).get(VALIDATION_MAE_TAG)
    return float(value) if value else None


def register_production_model(engine: Engine | None = None, model_name: str | None = None) -> int:
    """Validate, fit, register and promote the configured challenger to Production.

    The walk-forward folds of ``best_params`` give the version its validation baseline;
    the model itself is then fitted on all labelled data.
    """
    engine = engine or get_engine()
    config = load_model_config()
    name = model_name or config.registered_model_name

    pipeline, feature_cols, panel = train_production_model(engine)
    folds = walk_forward_folds(panel["trade_date"].to_numpy(), load_validation_config())
    validation = evaluate_model(panel, folds, make_challenger(feature_cols, config.best_params))
    params = {
        **config.best_params,
        "feature_version": load_feature_contract().version,
        "n_train_rows": len(panel),
    }
    return register_pipeline(
        pipeline,
        feature_cols,
        panel.head(5),
        name,
        params,
        reference_features=panel,
        validation_metrics=validation,
    )


def load_production_model(model_name: str | None = None) -> PyFuncModel:
    """Load the Production-stage model by stage (never from a file path)."""
    configure_mlflow()
    name = model_name or load_model_config().registered_model_name
    return mlflow.pyfunc.load_model(f"models:/{name}/Production")


def get_version_info(version: str, model_name: str | None = None) -> dict[str, Any]:
    """Return version/stage/run/tags of one registered version (same shape as below)."""
    configure_mlflow()
    name = model_name or load_model_config().registered_model_name
    v = MlflowClient().get_model_version(name, version)
    return {
        "name": name,
        "version": v.version,
        "stage": v.current_stage,
        "run_id": v.run_id,
        "tags": dict(v.tags),
    }


def get_production_info(model_name: str | None = None) -> dict[str, Any]:
    """Return version/stage/run/tags of the current Production model, or ``{}``."""
    configure_mlflow()
    name = model_name or load_model_config().registered_model_name
    client = MlflowClient()
    versions = client.get_latest_versions(name, stages=["Production"])
    if not versions:
        return {}
    v = versions[0]
    return {
        "name": name,
        "version": v.version,
        "stage": v.current_stage,
        "run_id": v.run_id,
        "tags": dict(v.tags),
    }


def main() -> int:
    """Register and promote the production model, then print its registry info."""
    version = register_production_model()
    info = get_production_info()
    print(f"Registered {info.get('name')} v{version} -> stage {info.get('stage')}")
    print(f"  run_id: {info.get('run_id')}  tags: {info.get('tags')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
