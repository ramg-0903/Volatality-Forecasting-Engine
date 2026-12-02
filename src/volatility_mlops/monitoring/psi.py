"""Population Stability Index and the drift verdict (build-plan section 10.2 / 10.4).

The *decision* half of drift monitoring, kept pure and deterministic so it can be unit
tested against hand calculations and is immune to Evidently's API churn. Evidently is
used only to render the HTML report (see ``drift.py``); the numbers that drive the
verdict and the stored ``drift_stats`` come from here.

PSI compares a *reference* distribution against a *current* one by binning the
reference into quantiles and summing ``(cur_frac - ref_frac) * ln(cur_frac / ref_frac)``
over the bins. Rule of thumb: < 0.10 stable, 0.10-0.25 moderate, > 0.25 large shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

DRIFT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "drift.yml"


@dataclass(frozen=True)
class DriftConfig:
    """Drift thresholds from ``config/drift.yml``."""

    current_window_days: int
    min_observations: int
    psi_warning: float
    psi_alert: float
    share_drifting_warning: float
    share_drifting_alert: float
    psi_bins: int


def load_drift_config(path: Path = DRIFT_CONFIG_PATH) -> DriftConfig:
    """Load drift thresholds from ``drift.yml``."""
    data = yaml.safe_load(path.read_text())
    return DriftConfig(
        current_window_days=int(data["current_window_days"]),
        min_observations=int(data["min_observations"]),
        psi_warning=float(data["psi_warning"]),
        psi_alert=float(data["psi_alert"]),
        share_drifting_warning=float(data["share_drifting_warning"]),
        share_drifting_alert=float(data["share_drifting_alert"]),
        psi_bins=int(data["psi_bins"]),
    )


def _finite(values: npt.ArrayLike) -> np.ndarray:
    """Return the finite entries of ``values`` as a float array."""
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def psi(
    reference: npt.ArrayLike, current: npt.ArrayLike, bins: int = 10, epsilon: float = 1e-6
) -> float:
    """Population Stability Index of ``current`` versus ``reference`` (0 = identical).

    Bins are the ``bins``-quantile edges of the reference (deciles by default). Empty
    bins are floored at ``epsilon`` so the log term stays finite. A reference with no
    variation (all equal) or an empty window yields ``0.0`` -- there is nothing to drift
    against.

    Args:
        reference: Reference-window values (the training distribution).
        current: Current-window values.
        bins: Number of quantile bins.
        epsilon: Floor for empty-bin fractions.

    Returns:
        The PSI, a non-negative float.
    """
    ref = _finite(reference)
    cur = _finite(current)
    if ref.size == 0 or cur.size == 0:
        return 0.0

    # Quantile edges from the reference; collapse to a single open interval if the
    # reference is (near-)constant so we never create zero-width bins.
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_frac = np.clip(ref_counts / ref.size, epsilon, None)
    cur_frac = np.clip(cur_counts / cur.size, epsilon, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def feature_psi(
    reference: pd.DataFrame, current: pd.DataFrame, feature_cols: list[str], bins: int = 10
) -> dict[str, float]:
    """PSI per feature column (reference vs current)."""
    return {
        col: psi(reference[col].to_numpy(), current[col].to_numpy(), bins=bins)
        for col in feature_cols
    }


@dataclass(frozen=True)
class DriftVerdict:
    """Outcome of the drift assessment: the overall call plus the supporting numbers."""

    verdict: str  # "ok" | "warning" | "alert"
    share_drifting: float
    features_warning: list[str]
    features_alert: list[str]
    prediction_psi: float
    reason: str


def assess_drift(
    per_feature_psi: dict[str, float], prediction_psi: float, config: DriftConfig
) -> DriftVerdict:
    """Turn per-feature and prediction PSI into an overall verdict (pure, no I/O).

    Escalates to ``alert`` when any single feature or the prediction distribution
    breaches the alert band, or when the *share* of features drifting is broad enough;
    to ``warning`` on the corresponding softer conditions; otherwise ``ok``. Broad drift
    (many features at once) is treated as more serious than a single feature moving.
    """
    n = len(per_feature_psi)
    features_warning = sorted(c for c, v in per_feature_psi.items() if v >= config.psi_warning)
    features_alert = sorted(c for c, v in per_feature_psi.items() if v >= config.psi_alert)
    share_drifting = len(features_warning) / n if n else 0.0

    if (
        features_alert
        or prediction_psi >= config.psi_alert
        or share_drifting >= config.share_drifting_alert
    ):
        verdict = "alert"
    elif (
        features_warning
        or prediction_psi >= config.psi_warning
        or share_drifting >= config.share_drifting_warning
    ):
        verdict = "warning"
    else:
        verdict = "ok"

    reason = (
        f"{len(features_warning)}/{n} features over PSI {config.psi_warning:g} "
        f"(share {share_drifting:.0%}), {len(features_alert)} over {config.psi_alert:g}; "
        f"prediction PSI {prediction_psi:.3f}"
    )
    return DriftVerdict(
        verdict=verdict,
        share_drifting=share_drifting,
        features_warning=features_warning,
        features_alert=features_alert,
        prediction_psi=prediction_psi,
        reason=reason,
    )
