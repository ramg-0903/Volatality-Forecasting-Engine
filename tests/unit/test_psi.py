"""Unit tests for the drift statistics (build-plan section 10.2).

Pure: no database, no MLflow, no Evidently. PSI and the out-of-range share are checked
against hand calculations, plus their edge cases (empty, constant, non-finite input).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_mlops.monitoring.psi import (
    load_drift_config,
    out_of_range_share,
    psi,
    window_statistics,
)


def test_psi_matches_a_hand_calculation():
    # Reference 0..9 in 2 bins splits at the median 4.5 -> 50% / 50%.
    # Current has 8 values in the low bin and 2 in the high bin -> 80% / 20%.
    # PSI = (0.8-0.5)*ln(0.8/0.5) + (0.2-0.5)*ln(0.2/0.5) = 0.3*ln(1.6) + 0.3*ln(2.5)
    reference = np.arange(10)
    current = np.array([0] * 8 + [9] * 2)
    expected = 0.3 * np.log(1.6) + 0.3 * np.log(2.5)
    assert psi(reference, current, bins=2) == pytest.approx(expected, abs=1e-12)
    assert expected == pytest.approx(0.415888, abs=1e-6)


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(0, 1, 5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_similar_samples_small():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)) < 0.05


def test_psi_is_monotonic_in_shift():
    rng = np.random.default_rng(3)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0.5, 1, 5000)) < psi(ref, rng.normal(2.0, 1, 5000))


def test_values_beyond_the_reference_still_count():
    # Everything above the reference maximum lands in the open top bin.
    ref = np.arange(100, dtype=float)
    shifted = psi(ref, np.full(50, 1_000.0))
    assert np.isfinite(shifted)
    assert shifted > 1.0


def test_psi_empty_or_constant_is_zero():
    ref = np.random.default_rng(4).normal(0, 1, 500)
    assert psi(ref, np.array([])) == 0.0
    assert psi(np.array([]), ref) == 0.0
    assert psi(np.full(500, 3.0), np.full(200, 3.0)) == 0.0


def test_psi_ignores_nan_and_inf():
    rng = np.random.default_rng(5)
    ref = rng.normal(0, 1, 2000)
    cur = rng.normal(0, 1, 1000)
    with_junk = np.concatenate([cur, [np.nan, np.inf, -np.inf]])
    assert psi(ref, with_junk) == pytest.approx(psi(ref, cur))


def test_out_of_range_share_matches_hand_count():
    # 2 of 5 values fall outside [1, 3]: 0 below, 5 above.
    assert out_of_range_share([0, 1, 2, 3, 5], low=1, high=3) == pytest.approx(0.4)
    assert out_of_range_share([1, 3], low=1, high=3) == 0.0  # the bounds are inside


def test_out_of_range_share_edge_cases():
    assert out_of_range_share([], low=0, high=1) == 0.0
    assert out_of_range_share([np.nan, 5.0], low=0, high=1) == 1.0  # nan dropped, 5 is out


def test_window_statistics_matches_individual_calls():
    rng = np.random.default_rng(6)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(5, 2, 1000)})
    cur = pd.DataFrame({"a": rng.normal(1, 1, 200), "b": rng.normal(5, 2, 200)})
    low, high = {"a": -2.0, "b": 1.0}, {"a": 2.0, "b": 9.0}
    psi_by, range_by = window_statistics(ref, cur, ["a", "b"], low, high, bins=10)
    assert psi_by["a"] == pytest.approx(psi(ref["a"], cur["a"]))
    assert range_by["b"] == pytest.approx(out_of_range_share(cur["b"], 1.0, 9.0))


def test_drift_config_loads_from_yaml():
    cfg = load_drift_config()
    assert cfg.current_window_days == 21
    assert "calendar" in cfg.exclude_groups
    assert cfg.alert_false_alarm_rate < cfg.warning_false_alarm_rate
    assert cfg.range_quantile_low < cfg.range_quantile_high
