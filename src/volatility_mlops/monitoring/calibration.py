"""Drift thresholds learned from history, and the drift verdict (build-plan section 10.4).

Why calibrate: comparing a 21-day block of consecutive days with 16 years of pooled
history makes raw PSI large even when nothing is wrong, because volatility and market
conditions persist for months. Fixed textbook bands (0.10 / 0.25) therefore fire on
every normal day. Instead, each model's thresholds are learned from its own training
history:

1. Draw ``calibration_windows`` random 21-trading-day windows from the training period
   ("normal" history, where by definition the model was not facing unseen data).
2. For every monitored column, compute PSI and the out-of-training-range share of each
   window against the frozen reference.
3. Keep PSI only for columns where it carries signal: if a column's *median* PSI over
   normal windows exceeds ``psi_saturation_median``, PSI says "different" for any
   window and is dropped for that column (it stays range-checked).
4. Pick one per-column quantile ``q`` such that, across the normal windows, at most
   ``warning_false_alarm_rate`` of windows have ANY column beyond its ``q``-quantile
   (and likewise a stricter ``q`` for alerts). Setting the thresholds jointly controls
   the false-alarm rate of the whole verdict, not of each column separately -- with
   ~23 columns each at its own 1% level, "any column trips" would fire ~20% of the time.

The result (:class:`DriftCalibration`) is stored next to the model's frozen reference, so
a model's drift is always judged against what was normal *for that model's training
data*. The forecast itself is monitored as one more column (``predicted_vol``) -- the
prediction-drift check of section 10.2.

Limits, stated plainly:

- The false-alarm targets hold on the calibration windows by construction (the thresholds
  are their quantiles), so a rate measured on overlapping windows of the same history is
  in-sample too. On a later period the rate depends heavily on the period: calibrated to
  2021-10, 2022-26 alerts on ~45% of windows (rate hikes, an inverted curve -- arguably
  real regime change); calibrated to 2023-05, 2023-26 alerts on 0-3%. There is no single
  honest "out-of-sample false-alarm rate" to quote.
- With ~1000 heavily overlapping windows the joint quantiles land near 0.99 (warning) and
  0.999 (alert), so an alert threshold is roughly the worst episode in training: "alert"
  means "beyond anything the model was trained on". Some alert thresholds sit at the
  maximum PSI attainable with ``psi_bins`` bins (or a range share of 1.0) and cannot trip
  on their own; for a few columns warning and alert differ by less than one row. The
  thresholds also move slightly with ``calibration_seed`` (which windows are drawn).
- Forecast drift is weak. ``predicted_vol``'s PSI saturates, so it is range-checked
  only, and a tree model cannot extrapolate: even tripled volatility inputs move ~2% of
  forecasts out of the training range. Input drift is caught by the feature columns, not
  by ``predicted_vol``; a forecast collapsing *inside* its range is not caught at all.
- ``predicted_vol`` on the training rows is the model's in-sample fit; live forecasts are
  out-of-sample and may be slightly more dispersed for that reason alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from volatility_mlops.monitoring.psi import DriftConfig, window_statistics

PREDICTION_COLUMN = "predicted_vol"

# Candidate per-column quantiles searched for the joint false-alarm target.
_QUANTILE_GRID = np.linspace(0.90, 1.0, 201)


@dataclass(frozen=True)
class DriftCalibration:
    """Per-column thresholds learned from normal training history."""

    monitored_columns: list[str]
    psi_columns: list[str]  # subset of monitored_columns where PSI carries signal
    range_low: dict[str, float]
    range_high: dict[str, float]
    psi_warning: dict[str, float]
    psi_alert: dict[str, float]
    range_warning: dict[str, float]
    range_alert: dict[str, float]
    null_median_psi: dict[str, float]
    warning_quantile: float
    alert_quantile: float
    share_alert: float | None  # broad drift: this share of columns at warning -> alert (None: off)
    n_windows: int
    window_days: int  # window length and PSI bins the thresholds are valid for
    psi_bins: int
    train_start: date
    train_end: date

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form (dates as ISO strings)."""
        out = asdict(self)
        out["train_start"] = self.train_start.isoformat()
        out["train_end"] = self.train_end.isoformat()
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DriftCalibration:
        """Inverse of :meth:`to_dict`."""
        fields = dict(data)
        fields["train_start"] = date.fromisoformat(fields["train_start"])
        fields["train_end"] = date.fromisoformat(fields["train_end"])
        return cls(**fields)


def _joint_quantile(
    psi_matrix: np.ndarray,
    range_matrix: np.ndarray,
    target_rate: float,
    also_tripped: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Smallest grid quantile whose per-column thresholds keep the window rate <= target.

    A window "trips" when any column exceeds its threshold (PSI or range), or when
    ``also_tripped`` is set for it (another rule that fires at the same level, e.g. broad
    drift). Both matrices are windows x monitored columns; columns not checked by PSI hold
    0, so their PSI threshold is 0 and ``0 > 0`` never trips.

    Returns ``(q, psi_thresholds, range_thresholds)``; columns are compared with ``>``.
    """
    extra = np.zeros(len(range_matrix), dtype=bool) if also_tripped is None else also_tripped
    for q in _QUANTILE_GRID:  # ends at 1.0, where no column trips
        tp = np.quantile(psi_matrix, q, axis=0)
        tr = np.quantile(range_matrix, q, axis=0)
        tripped = ((psi_matrix > tp) | (range_matrix > tr)).any(axis=1) | extra
        if np.mean(tripped) <= target_rate:
            break
    return float(q), tp, tr


def _broad_share_threshold(null_share: np.ndarray, budget: float, floor: float) -> float | None:
    """Smallest share ``s >= floor`` reached by at most ``budget`` of normal windows.

    Args:
        null_share: Per normal window, the share of monitored columns at warning level.
        budget: Allowed fraction of normal windows with share >= the threshold.
        floor: Never alert on broad drift below this share.

    Returns:
        The threshold, or ``None`` (rule off) if even the largest share observed is
        reached by more than ``budget`` of normal windows.
    """
    fitting = [float(s) for s in np.unique(null_share) if np.mean(null_share >= s) <= budget]
    return max(fitting[0], floor) if fitting else None


def calibrate_drift(
    history: pd.DataFrame, reference: pd.DataFrame, columns: list[str], config: DriftConfig
) -> DriftCalibration:
    """Learn per-column drift thresholds from normal training history (pure, no I/O).

    Args:
        history: The model's training rows: ``trade_date`` plus ``columns`` (including
            ``predicted_vol``, the model's own forecasts on those rows).
        reference: The frozen reference sample with the same ``columns``.
        columns: Monitored columns.
        config: Drift parameters (window length, number of windows, targets, ...).

    Returns:
        The calibration, deterministic for a given input and ``calibration_seed``.

    Raises:
        ValueError: If the history is shorter than one current window.
    """
    hist = history.sort_values("trade_date").reset_index(drop=True)
    row_dates = hist["trade_date"].to_numpy()
    dates = np.unique(row_dates)
    window = config.current_window_days
    n_starts = len(dates) - window + 1
    if n_starts < 1:
        raise ValueError(f"history has {len(dates)} dates; need at least {window}")

    rng = np.random.default_rng(config.calibration_seed)
    starts = np.sort(
        rng.choice(n_starts, size=min(config.calibration_windows, n_starts), replace=False)
    )

    low = {c: float(np.nanquantile(reference[c], config.range_quantile_low)) for c in columns}
    high = {c: float(np.nanquantile(reference[c], config.range_quantile_high)) for c in columns}

    psi_rows, range_rows = [], []
    for s in starts:
        lo = np.searchsorted(row_dates, dates[s], side="left")
        hi = np.searchsorted(row_dates, dates[s + window - 1], side="right")
        psi_by, range_by = window_statistics(
            reference, hist.iloc[lo:hi], columns, low, high, config.psi_bins
        )
        psi_rows.append([psi_by[c] for c in columns])
        range_rows.append([range_by[c] for c in columns])
    psi_all, range_all = np.array(psi_rows), np.array(range_rows)

    null_median = dict(zip(columns, np.median(psi_all, axis=0).tolist(), strict=True))
    psi_cols = [c for c in columns if null_median[c] <= config.psi_saturation_median]
    psi_all[:, [c not in psi_cols for c in columns]] = 0.0  # saturated: range-checked only

    # 1. Warning thresholds: at most warning_false_alarm_rate of normal windows warn.
    qw, tpw, trw = _joint_quantile(psi_all, range_all, config.warning_false_alarm_rate)

    # 2. Broad drift: the share of columns at warning level that only alert_rate/2 of
    #    normal windows reach, never below the configured floor. Correlated columns (the
    #    volatility features move together) make a fixed share fire far too often.
    null_share = ((psi_all > tpw) | (range_all > trw)).mean(axis=1)
    share_alert = _broad_share_threshold(
        null_share, config.alert_false_alarm_rate / 2, config.share_drifting_alert
    )
    broad = (
        null_share >= share_alert if share_alert is not None else np.zeros(len(null_share), bool)
    )

    # 3. Alert thresholds: the whole alert rule (any column OR broad) stays within target.
    #    The target is stricter and broad only adds trips, so qa >= qw: alert thresholds
    #    are never below warning ones.
    qa, tpa, tra = _joint_quantile(psi_all, range_all, config.alert_false_alarm_rate, broad)

    def by_column(values: np.ndarray, keep: list[str]) -> dict[str, float]:
        return {c: float(v) for c, v in zip(columns, values, strict=True) if c in keep}

    return DriftCalibration(
        monitored_columns=list(columns),
        psi_columns=psi_cols,
        range_low=low,
        range_high=high,
        psi_warning=by_column(tpw, psi_cols),
        psi_alert=by_column(tpa, psi_cols),
        range_warning=by_column(trw, columns),
        range_alert=by_column(tra, columns),
        null_median_psi=null_median,
        warning_quantile=qw,
        alert_quantile=qa,
        share_alert=share_alert,
        n_windows=int(len(starts)),
        window_days=window,
        psi_bins=config.psi_bins,
        train_start=pd.Timestamp(dates[0]).date(),
        train_end=pd.Timestamp(dates[-1]).date(),
    )


@dataclass(frozen=True)
class DriftVerdict:
    """Outcome of one drift assessment: the overall call plus the evidence."""

    verdict: str  # "ok" | "warning" | "alert"
    columns_warning: list[str]
    columns_alert: list[str]
    share_drifting: float
    prediction_drift: bool
    reason: str


def assess_drift(
    psi_by_column: dict[str, float],
    range_by_column: dict[str, float],
    calibration: DriftCalibration,
) -> DriftVerdict:
    """Turn one window's statistics into a verdict using the learned thresholds (pure).

    A column is at warning (alert) level when its PSI -- for PSI columns -- or its
    out-of-range share exceeds the column's warning (alert) threshold. The verdict is
    ``alert`` if any column is at alert level or the share of columns at warning level
    reaches the calibrated ``share_alert`` (broad drift); ``warning`` if any column is at
    warning level; otherwise ``ok``. Every threshold comes from the calibration.
    """
    cal = calibration

    def beyond(psi_t: dict[str, float], range_t: dict[str, float]) -> list[str]:
        hits = {c for c in cal.psi_columns if psi_by_column[c] > psi_t[c]}
        hits |= {c for c in cal.monitored_columns if range_by_column[c] > range_t[c]}
        return sorted(hits)

    warning = beyond(cal.psi_warning, cal.range_warning)
    alert = beyond(cal.psi_alert, cal.range_alert)
    n = len(cal.monitored_columns)  # >= 1: predicted_vol is always monitored
    share = len(warning) / n

    broad = cal.share_alert is not None and share >= cal.share_alert
    if alert or broad:
        verdict = "alert"
    elif warning:
        verdict = "warning"
    else:
        verdict = "ok"

    prediction_drift = PREDICTION_COLUMN in warning
    shown = ", ".join(warning[:5]) + (", ..." if len(warning) > 5 else "")
    reason = (
        f"{len(warning)}/{n} monitored columns beyond their normal-history thresholds "
        f"(share {share:.0%}), {len(alert)} at alert level"
        + (f": {shown}" if warning else "")
        + ("; the forecast distribution itself has shifted" if prediction_drift else "")
    )
    return DriftVerdict(
        verdict=verdict,
        columns_warning=warning,
        columns_alert=alert,
        share_drifting=share,
        prediction_drift=prediction_drift,
        reason=reason,
    )
