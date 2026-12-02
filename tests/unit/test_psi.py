"""Unit tests for PSI and the drift verdict (build-plan section 10.2 / Day 22).

Pure: no database, no MLflow, no Evidently. Covers PSI behaviour (identical -> 0,
shifted -> large, monotonic, degenerate -> 0) and every branch of the verdict logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_mlops.monitoring.psi import (
    DriftConfig,
    assess_drift,
    feature_psi,
    load_drift_config,
    psi,
)

CONFIG = DriftConfig(
    current_window_days=21,
    min_observations=30,
    psi_warning=0.10,
    psi_alert=0.25,
    share_drifting_warning=0.25,
    share_drifting_alert=0.50,
    psi_bins=10,
)


def test_psi_identical_is_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_similar_samples_small():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 5000)
    cur = rng.normal(0, 1, 5000)  # same distribution, different draw
    assert psi(ref, cur) < CONFIG.psi_warning


def test_psi_disjoint_distributions_large():
    rng = np.random.default_rng(2)
    ref = rng.normal(0, 1, 5000)
    cur = rng.normal(10, 1, 5000)  # fully shifted away
    assert psi(ref, cur) > CONFIG.psi_alert


def test_psi_is_monotonic_in_shift():
    rng = np.random.default_rng(3)
    ref = rng.normal(0, 1, 5000)
    small = psi(ref, rng.normal(0.5, 1, 5000))
    large = psi(ref, rng.normal(2.0, 1, 5000))
    assert small < large


def test_psi_empty_or_constant_is_zero():
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, 500)
    assert psi(ref, np.array([])) == 0.0  # empty current
    assert psi(np.array([]), ref) == 0.0  # empty reference
    assert psi(np.full(500, 3.0), np.full(200, 3.0)) == 0.0  # constant reference


def test_psi_ignores_nan_and_inf():
    rng = np.random.default_rng(5)
    ref = rng.normal(0, 1, 2000)
    cur = np.concatenate([rng.normal(0, 1, 1000), [np.nan, np.inf, -np.inf]])
    assert psi(ref, cur) < CONFIG.psi_warning  # the non-finite values are dropped, not counted


def test_feature_psi_covers_all_columns():
    rng = np.random.default_rng(6)
    cols = ["a", "b", "c"]
    ref = pd.DataFrame({c: rng.normal(0, 1, 1000) for c in cols})
    cur = pd.DataFrame({c: rng.normal(0, 1, 500) for c in cols})
    out = feature_psi(ref, cur, cols)
    assert set(out) == set(cols)
    assert all(v >= 0 for v in out.values())


def test_verdict_ok_when_nothing_drifts():
    per_feature = {f"f{i}": 0.02 for i in range(24)}
    v = assess_drift(per_feature, prediction_psi=0.01, config=CONFIG)
    assert v.verdict == "ok"
    assert v.share_drifting == 0.0


def test_verdict_warning_on_a_single_moderate_feature():
    per_feature = {f"f{i}": 0.02 for i in range(24)}
    per_feature["f0"] = 0.15  # one feature in the warning band
    v = assess_drift(per_feature, prediction_psi=0.0, config=CONFIG)
    assert v.verdict == "warning"
    assert v.features_warning == ["f0"]
    assert v.features_alert == []


def test_verdict_alert_on_a_single_severe_feature():
    per_feature = {f"f{i}": 0.02 for i in range(24)}
    per_feature["f0"] = 0.40  # one feature in the alert band
    v = assess_drift(per_feature, prediction_psi=0.0, config=CONFIG)
    assert v.verdict == "alert"
    assert "f0" in v.features_alert


def test_verdict_alert_on_broad_shallow_drift():
    # 13/24 features in the warning band (share 0.54 > 0.50) but none individually severe.
    per_feature = {f"f{i}": (0.15 if i < 13 else 0.02) for i in range(24)}
    v = assess_drift(per_feature, prediction_psi=0.0, config=CONFIG)
    assert v.features_alert == []
    assert v.share_drifting > CONFIG.share_drifting_alert
    assert v.verdict == "alert"  # breadth escalates even without a single severe feature


def test_verdict_alert_on_prediction_drift_alone():
    per_feature = {f"f{i}": 0.02 for i in range(24)}
    v = assess_drift(per_feature, prediction_psi=0.9, config=CONFIG)
    assert v.verdict == "alert"


def test_drift_config_loads_from_yaml():
    cfg = load_drift_config()
    assert cfg.current_window_days == 21
    assert cfg.psi_warning < cfg.psi_alert
    assert cfg.share_drifting_warning < cfg.share_drifting_alert
