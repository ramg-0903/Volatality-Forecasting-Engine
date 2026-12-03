"""Unit tests for drift calibration and the verdict (build-plan section 10.4).

Pure: no database, no MLflow. A synthetic panel has one *fast* column (fresh noise every
row, like daily returns) and one *slow*, market-wide column (one persistent value per
date shared by every ticker, like VIX or interest rates). Calibration must keep PSI for
the fast column, drop it for the slow one, not alert on the history it was learned from,
hold its false-alarm target on LATER data from the same stationary process, and still
catch a real shift. The two search helpers are checked exactly on hand-made arrays.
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
    _broad_share_threshold,
    _joint_quantile,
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


def _every_window(panel: pd.DataFrame, step: int) -> list[pd.DataFrame]:
    dates = np.array(sorted(panel["trade_date"].unique()))
    return [
        panel[panel["trade_date"].isin(dates[s : s + 21])] for s in range(0, len(dates) - 20, step)
    ]


def _verdict(window, reference, cal) -> str:
    psi_by, range_by = window_statistics(
        reference, window, cal.monitored_columns, cal.range_low, cal.range_high
    )
    return assess_drift(psi_by, range_by, cal).verdict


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


def test_calibration_is_deterministic_and_round_trips_through_json(history, reference, calibration):
    again = calibrate_drift(history, reference, COLUMNS, CONFIG)
    assert again == calibration
    assert DriftCalibration.from_dict(json.loads(json.dumps(calibration.to_dict()))) == calibration


def test_training_history_rarely_alerts(history, reference, calibration):
    # In-sample by construction (the thresholds are quantiles of these windows): the
    # regression test for the old fixed-band design, which alerted on ~every window.
    verdicts = pd.Series([_verdict(w, reference, calibration) for w in _every_window(history, 3)])
    assert len(verdicts) > 250
    assert (verdicts == "alert").mean() <= 0.05
    assert (verdicts == "ok").mean() >= 0.80


def test_false_alarm_target_holds_on_later_data():
    # Out of sample: calibrate on the first 800 dates of a stationary process, then score
    # non-overlapping windows from the 400 dates after. (A persistent column would wander
    # outside its training range later on and alert -- correctly, it is a new regime --
    # so this panel has only stationary columns.)
    panel = _panel(n_dates=1200, seed=5).drop(columns="slow")
    columns = ["fast", PREDICTION_COLUMN]
    cut = sorted(panel["trade_date"].unique())[800]
    early, late = panel[panel["trade_date"] < cut], panel[panel["trade_date"] >= cut]
    ref = early.sample(n=3000, random_state=0)
    cal = calibrate_drift(early, ref, columns, CONFIG)
    verdicts = pd.Series([_verdict(w, ref, cal) for w in _every_window(late, 21)])
    assert len(verdicts) >= 18
    assert (verdicts == "alert").mean() <= 0.10  # target 2%; few windows, so some slack
    assert (verdicts != "ok").mean() <= 0.30  # target 10%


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


# --- the two search helpers, on hand-made arrays -------------------------------------


def test_broad_share_threshold_is_the_smallest_share_within_budget():
    # 100 normal windows: share 0.0 in 90, 0.5 in 6, 0.75 in 3, 1.0 in 1.
    shares = np.array([0.0] * 90 + [0.5] * 6 + [0.75] * 3 + [1.0] * 1)
    # >= 0.5 happens in 10% of windows, >= 0.75 in 4%, >= 1.0 in 1%.
    assert _broad_share_threshold(shares, budget=0.04, floor=0.5) == 0.75
    assert _broad_share_threshold(shares, budget=0.01, floor=0.5) == 1.0
    assert _broad_share_threshold(shares, budget=0.20, floor=0.6) == 0.6  # floor wins
    # Even "every column at once" (share 1.0) happens in 5% > 1% of windows: rule off.
    assert _broad_share_threshold(np.array([0.0] * 95 + [1.0] * 5), 0.01, 0.5) is None


def test_joint_quantile_counts_a_window_once_and_includes_the_extra_rule():
    # Two columns, 100 windows. Column 0 is high in windows 0-4, column 1 in windows 3-7:
    # 8 distinct windows are unusual, so a 10% target needs no trip beyond them.
    range_m = np.zeros((100, 2))
    range_m[0:5, 0] = 1.0
    range_m[3:8, 1] = 1.0
    psi_m = np.zeros((100, 2))  # PSI not used for either column
    q, tp, tr = _joint_quantile(psi_m, range_m, target_rate=0.10)
    assert q == pytest.approx(0.9)  # smallest grid point
    tripped = ((psi_m > tp) | (range_m > tr)).any(axis=1)
    assert tripped.mean() <= 0.10
    # A 4% target cannot allow 8 unusual windows: every threshold must cover them.
    q4, _, tr4 = _joint_quantile(psi_m, range_m, target_rate=0.04)
    assert (tr4 >= 1.0).all() and q4 > q
    # An 8% target allows the 8 unusual windows on their own -- but not once an extra
    # rule (e.g. broad drift) also trips 5 other windows: then no column may trip.
    q8, _, _ = _joint_quantile(psi_m, range_m, target_rate=0.08)
    extra = np.zeros(100, dtype=bool)
    extra[50:55] = True
    q8_extra, _, tr8_extra = _joint_quantile(psi_m, range_m, 0.08, also_tripped=extra)
    assert q8_extra > q8 and (tr8_extra >= 1.0).all()
    # If the extra rule alone exceeds the target, the search ends at the top of the grid.
    assert _joint_quantile(psi_m, range_m, 0.04, also_tripped=extra)[0] == pytest.approx(1.0)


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
    psi_bins=10,
    train_start=date(2010, 1, 4),
    train_end=date(2026, 8, 10),
)
QUIET_PSI = {"a": 0.01, "b": 0.01, PREDICTION_COLUMN: 0.01}
QUIET_RANGE = {"a": 0.0, "b": 0.0, PREDICTION_COLUMN: 0.0}


def _assess(psi_by=None, range_by=None):
    return assess_drift({**QUIET_PSI, **(psi_by or {})}, {**QUIET_RANGE, **(range_by or {})}, HAND)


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
