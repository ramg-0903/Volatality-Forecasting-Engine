"""Unit tests for drift calibration and the verdict (build-plan section 10.4).

Pure: no database, no MLflow. A synthetic panel has one *fast* column (fresh noise every
row, like daily returns) and one *slow*, market-wide column (one persistent value per
date shared by every ticker, like VIX or interest rates). Calibration must keep PSI for
the fast column, drop it for the slow one, hold its false-alarm target on normal
history, and still catch a real shift.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from volatility_mlops.monitoring.calibration import (
    PREDICTION_COLUMN,
    DriftCalibration,
    assess_drift,
    calibrate_drift,
)
from volatility_mlops.monitoring.psi import DriftConfig, window_statistics

CONFIG = DriftConfig(
    current_window_days=21,
    min_observations=30,
    psi_bins=10,
    exclude_groups=(),
    calibration_windows=300,
    calibration_seed=0,
    psi_saturation_median=0.6,
    range_quantile_low=0.005,
    range_quantile_high=0.995,
    warning_false_alarm_rate=0.10,
    alert_false_alarm_rate=0.02,
    share_drifting_alert=0.50,
    max_staleness_days=3,
)
COLUMNS = ["fast", "slow", PREDICTION_COLUMN]


def _panel(n_dates: int = 800, n_tickers: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    slow = np.zeros(n_dates)
    for t in range(1, n_dates):  # persistent AR(1): today is mostly yesterday
        slow[t] = 0.97 * slow[t - 1] + rng.normal(0, 0.25)
    start = date(2015, 1, 1)
    rows = []
    for t in range(n_dates):
        fast = rng.normal(0, 1, n_tickers)
        for k in range(n_tickers):
            rows.append(
                {
                    "trade_date": start + timedelta(days=t),
                    "fast": fast[k],
                    "slow": slow[t],
                    PREDICTION_COLUMN: float(np.exp(0.1 * fast[k])),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return _panel()


@pytest.fixture(scope="module")
def reference(history) -> pd.DataFrame:
    return history.sample(n=3000, random_state=0)


@pytest.fixture(scope="module")
def calibration(history, reference) -> DriftCalibration:
    return calibrate_drift(history, reference, COLUMNS, CONFIG)


def _windows(panel: pd.DataFrame, n: int, seed: int) -> list[pd.DataFrame]:
    dates = np.array(sorted(panel["trade_date"].unique()))
    starts = np.random.default_rng(seed).choice(len(dates) - 21, size=n, replace=False)
    return [panel[panel["trade_date"].isin(dates[s : s + 21])] for s in starts]


def _verdict(window, reference, cal) -> str:
    psi_by, range_by = window_statistics(
        reference, window, cal.monitored_columns, cal.range_low, cal.range_high
    )
    return assess_drift(psi_by, range_by, cal, CONFIG).verdict


def test_psi_is_kept_for_fast_columns_and_dropped_for_slow_ones(calibration):
    assert "fast" in calibration.psi_columns
    assert "slow" not in calibration.psi_columns  # one regime value per window: PSI saturates
    assert calibration.null_median_psi["slow"] > CONFIG.psi_saturation_median
    assert set(calibration.range_warning) == set(COLUMNS)  # every column is range-checked


def test_alert_thresholds_are_never_below_warning(calibration):
    for c in calibration.psi_columns:
        assert calibration.psi_alert[c] >= calibration.psi_warning[c]
    for c in calibration.monitored_columns:
        assert calibration.range_alert[c] >= calibration.range_warning[c]
    assert calibration.alert_quantile >= calibration.warning_quantile


def test_broad_drift_threshold_respects_floor_and_budget(history, reference, calibration):
    # In this panel the forecast is a function of "fast", so the two always warn together:
    # 2 of 3 columns reach warning in ~every warning window -- far above the alert budget,
    # so the broad threshold must be raised past 2/3 (or the rule switched off).
    assert calibration.share_alert is None or calibration.share_alert > 2 / 3
    if calibration.share_alert is not None:
        assert calibration.share_alert >= CONFIG.share_drifting_alert


def test_calibration_is_deterministic_and_round_trips_through_json(history, reference, calibration):
    again = calibrate_drift(history, reference, COLUMNS, CONFIG)
    assert again == calibration
    assert DriftCalibration.from_dict(json.loads(json.dumps(calibration.to_dict()))) == calibration


def _held_out_windows(panel: pd.DataFrame) -> list[pd.DataFrame]:
    """Training-history windows whose start was NOT drawn for calibration."""
    dates = np.array(sorted(panel["trade_date"].unique()))
    n_starts = len(dates) - CONFIG.current_window_days + 1
    used = set(
        np.random.default_rng(CONFIG.calibration_seed).choice(
            n_starts, size=CONFIG.calibration_windows, replace=False
        )
    )
    starts = [s for s in range(n_starts) if s not in used]
    return [panel[panel["trade_date"].isin(dates[s : s + 21])] for s in starts]


def test_normal_history_rarely_alerts(history, reference, calibration):
    # Held-out windows of the training history: no drift by construction.
    held_out = _held_out_windows(history)
    verdicts = pd.Series([_verdict(w, reference, calibration) for w in held_out])
    assert len(held_out) > 400
    assert (verdicts == "alert").mean() <= 0.05
    assert (verdicts == "ok").mean() >= 0.80


def test_a_shift_in_a_fast_column_is_caught(history, reference, calibration):
    shifted = [w.assign(fast=w["fast"] + 3.0) for w in _windows(history, 30, 3)]
    verdicts = pd.Series([_verdict(w, reference, calibration) for w in shifted])
    assert (verdicts == "alert").all()


def test_a_slow_column_entering_unseen_values_is_caught(history, reference, calibration):
    # A regime the model never saw in training: the slow column moves past its range.
    beyond = calibration.range_high["slow"] + 1.0
    shifted = [w.assign(slow=beyond) for w in _windows(history, 30, 4)]
    verdicts = pd.Series([_verdict(w, reference, calibration) for w in shifted])
    assert (verdicts == "alert").all()


def test_history_shorter_than_a_window_is_refused(history, reference):
    short = history[history["trade_date"] < date(2015, 1, 15)]
    with pytest.raises(ValueError, match="need at least"):
        calibrate_drift(short, reference, COLUMNS, CONFIG)


# --- verdict branches on a hand-built calibration ------------------------------------

HAND = DriftCalibration(
    monitored_columns=["a", "b", PREDICTION_COLUMN],
    psi_columns=["a", PREDICTION_COLUMN],
    range_low={"a": 0.0, "b": 0.0, PREDICTION_COLUMN: 0.0},
    range_high={"a": 1.0, "b": 1.0, PREDICTION_COLUMN: 1.0},
    psi_warning={"a": 0.2, PREDICTION_COLUMN: 0.2},
    psi_alert={"a": 0.5, PREDICTION_COLUMN: 0.5},
    range_warning={"a": 0.05, "b": 0.05, PREDICTION_COLUMN: 0.05},
    range_alert={"a": 0.20, "b": 0.20, PREDICTION_COLUMN: 0.20},
    null_median_psi={"a": 0.05, "b": 5.0, PREDICTION_COLUMN: 0.05},
    warning_quantile=0.99,
    alert_quantile=0.999,
    share_alert=0.50,
    n_windows=100,
    window_days=21,
    train_start=date(2010, 1, 4),
    train_end=date(2026, 8, 10),
)
QUIET_PSI = {"a": 0.01, "b": 0.01, PREDICTION_COLUMN: 0.01}
QUIET_RANGE = {"a": 0.0, "b": 0.0, PREDICTION_COLUMN: 0.0}


def _assess(psi_by=None, range_by=None):
    return assess_drift(
        {**QUIET_PSI, **(psi_by or {})}, {**QUIET_RANGE, **(range_by or {})}, HAND, CONFIG
    )


def test_verdict_ok_when_everything_is_inside_normal_range():
    v = _assess()
    assert v.verdict == "ok"
    assert v.columns_warning == []
    assert not v.prediction_drift


def test_verdict_warning_on_moderate_psi():
    v = _assess(psi_by={"a": 0.3})
    assert v.verdict == "warning"
    assert v.columns_warning == ["a"]
    assert v.columns_alert == []


def test_verdict_alert_on_inputs_outside_the_training_range():
    v = _assess(range_by={"b": 0.5})
    assert v.verdict == "alert"
    assert v.columns_alert == ["b"]


def test_psi_is_ignored_for_range_only_columns():
    # "b" is range-checked only: even a huge PSI must not trip it.
    assert _assess(psi_by={"b": 50.0}).verdict == "ok"


def test_prediction_drift_is_reported():
    v = _assess(psi_by={PREDICTION_COLUMN: 0.3})
    assert v.prediction_drift
    assert "forecast" in v.reason


def test_broad_drift_escalates_to_alert():
    # 2 of 3 columns at warning level (share 0.67 >= 0.50), none at alert level.
    v = _assess(psi_by={"a": 0.3}, range_by={"b": 0.1})
    assert v.columns_alert == []
    assert v.share_drifting >= HAND.share_alert
    assert v.verdict == "alert"
