"""Unit tests for per-prediction outcome errors (build-plan section 10.3 / Day 23).

Pure: no database. Checks the error columns written to ``prediction_outcomes`` against
hand-computed values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_mlops.monitoring.resolve import outcome_errors


def test_perfect_forecast_has_zero_error():
    vols = pd.Series([0.15, 0.30, 0.60])
    out = outcome_errors(vols, vols.copy())
    assert np.allclose(out["abs_error"], 0.0)
    assert np.allclose(out["sq_error"], 0.0)
    assert np.allclose(out["qlike"], 0.0)


def test_errors_match_hand_computed_values():
    realized = pd.Series([0.20])
    predicted = pd.Series([0.25])
    out = outcome_errors(realized, predicted).iloc[0]
    assert out["abs_error"] == pytest.approx(0.05)
    assert out["sq_error"] == pytest.approx(0.0025)
    # QLIKE on variances: ratio = 0.04 / 0.0625 = 0.64 -> 0.64 - ln(0.64) - 1
    assert out["qlike"] == pytest.approx(0.64 - np.log(0.64) - 1.0)


def test_qlike_punishes_under_forecasting_more_than_over():
    # Same absolute miss (0.10) either side of a realized 0.30 vol.
    realized = pd.Series([0.30, 0.30])
    predicted = pd.Series([0.20, 0.40])  # under-forecast, over-forecast
    out = outcome_errors(realized, predicted)
    assert out["abs_error"].iloc[0] == pytest.approx(out["abs_error"].iloc[1])
    assert out["qlike"].iloc[0] > out["qlike"].iloc[1]  # missing risk costs more


def test_non_positive_vol_gives_nan_qlike_but_keeps_level_errors():
    out = outcome_errors(pd.Series([0.0]), pd.Series([0.2])).iloc[0]
    assert np.isnan(out["qlike"])  # log of a zero variance is undefined
    assert out["abs_error"] == pytest.approx(0.2)


def test_output_is_aligned_with_input_index():
    realized = pd.Series([0.2, 0.3], index=[10, 11])
    predicted = pd.Series([0.25, 0.3], index=[10, 11])
    out = outcome_errors(realized, predicted)
    assert list(out.index) == [10, 11]
