"""Drift statistics: PSI and the out-of-training-range share (build-plan section 10.2).

Pure and deterministic, so each statistic can be checked against a hand calculation.
How the statistics are turned into thresholds and a verdict lives in ``calibration.py``;
``drift.py`` fetches the data and records the result.

- **PSI** compares a *reference* distribution with a *current* one by binning the
  reference into quantiles and summing ``(cur_frac - ref_frac) * ln(cur_frac / ref_frac)``
  over the bins. 0 means identical; larger means more mass moved between bins.
- **Out-of-range share** is the fraction of current values outside the reference's
  ``[low, high]`` band -- inputs the model never saw in training.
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
    """Drift-monitoring parameters from ``config/drift.yml`` (see the file for meaning)."""

    current_window_days: int
    min_observations: int
    psi_bins: int
    exclude_groups: tuple[str, ...]
    calibration_windows: int
    calibration_seed: int
    psi_saturation_median: float
    range_quantile_low: float
    range_quantile_high: float
    warning_false_alarm_rate: float
    alert_false_alarm_rate: float
    share_drifting_alert: float
    max_staleness_days: int


def load_drift_config(path: Path = DRIFT_CONFIG_PATH) -> DriftConfig:
    """Load drift-monitoring parameters from ``drift.yml``."""
    data = yaml.safe_load(path.read_text())
    return DriftConfig(
        current_window_days=int(data["current_window_days"]),
        min_observations=int(data["min_observations"]),
        psi_bins=int(data["psi_bins"]),
        exclude_groups=tuple(data.get("exclude_groups", [])),
        calibration_windows=int(data["calibration_windows"]),
        calibration_seed=int(data["calibration_seed"]),
        psi_saturation_median=float(data["psi_saturation_median"]),
        range_quantile_low=float(data["range_quantile_low"]),
        range_quantile_high=float(data["range_quantile_high"]),
        warning_false_alarm_rate=float(data["warning_false_alarm_rate"]),
        alert_false_alarm_rate=float(data["alert_false_alarm_rate"]),
        share_drifting_alert=float(data["share_drifting_alert"]),
        max_staleness_days=int(data["max_staleness_days"]),
    )


def _finite(values: npt.ArrayLike) -> np.ndarray:
    """Return the finite entries of ``values`` as a float array."""
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def psi(
    reference: npt.ArrayLike, current: npt.ArrayLike, bins: int = 10, epsilon: float = 1e-6
) -> float:
    """Population Stability Index of ``current`` versus ``reference`` (0 = identical).

    Bins are the ``bins``-quantile edges of the reference (deciles by default), with the
    outer edges opened to +/-infinity so values beyond the reference still land in a bin.
    Empty bins are floored at ``epsilon`` so the log term stays finite. A reference with
    no variation (all equal) or an empty window yields ``0.0``.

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

    # Quantile edges from the reference; collapse duplicates so a (near-)constant
    # reference never creates zero-width bins.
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


def out_of_range_share(current: npt.ArrayLike, low: float, high: float) -> float:
    """Fraction of the finite ``current`` values strictly outside ``[low, high]``.

    Returns ``0.0`` for an empty window (nothing is out of range).
    """
    cur = _finite(current)
    if cur.size == 0:
        return 0.0
    return float(np.mean((cur < low) | (cur > high)))


def window_statistics(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    range_low: dict[str, float],
    range_high: dict[str, float],
    bins: int = 10,
) -> tuple[dict[str, float], dict[str, float]]:
    """PSI and out-of-range share for each column of one current window.

    Returns:
        ``(psi_by_column, out_of_range_by_column)``.
    """
    psi_by = {c: psi(reference[c].to_numpy(), current[c].to_numpy(), bins=bins) for c in columns}
    range_by = {
        c: out_of_range_share(current[c].to_numpy(), range_low[c], range_high[c]) for c in columns
    }
    return psi_by, range_by
