"""Integration tests for the drift monitor (build-plan section 10.2 / 10.4).

Marked ``integration``: needs Postgres (features + drift_reports) and a Production model
(for the frozen baseline and the forecasts). Verifies on the real data that:

- a report is written idempotently (same content on rerun) with the model's real
  training span as its reference window;
- the verdict does NOT fire on the training history -- in-sample by construction, but the
  regression test for the old design, which said "alert" on every window;
- real shifts ARE caught, data that is not current is reported as ``stale``, and a
  drift.yml that no longer matches the calibration is refused;
- the stored baseline is capped and excludes calendar features.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.models.evaluate import load_labeled_panel
from volatility_mlops.models.registry import get_production_info, load_production_model
from volatility_mlops.monitoring import drift
from volatility_mlops.monitoring.calibration import PREDICTION_COLUMN, assess_drift
from volatility_mlops.monitoring.drift import generate_drift_report
from volatility_mlops.monitoring.psi import load_drift_config, window_statistics
from volatility_mlops.monitoring.reference import MAX_REFERENCE_ROWS, load_drift_baseline

pytestmark = pytest.mark.integration

VALID_VERDICTS = {"ok", "warning", "alert", "stale", "insufficient_data"}


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture(scope="module")
def model_info():
    info = get_production_info()
    if not info:
        pytest.skip("no Production model registered; run `make register` first")
    return info


@pytest.fixture(scope="module")
def latest_date(engine):
    with engine.connect() as conn:
        return conn.execute(text("SELECT max(trade_date) FROM features")).scalar_one()


@pytest.fixture(scope="module")
def baseline(engine, model_info):
    """(panel with forecasts, reference, calibration) for the Production model."""
    cols = load_feature_contract().feature_names()
    model = load_production_model()

    def predict(rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(model.predict(rows[cols]), dtype=float)

    reference, calibration = load_drift_baseline(model_info)
    panel = load_labeled_panel(engine, cols)
    panel = panel.assign(**{PREDICTION_COLUMN: predict(panel)})
    return panel, reference, calibration


def _row(engine, report_date):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT overall_verdict, drift_stats, reference_start, reference_end, "
                "current_end FROM drift_reports WHERE report_date = :d"
            ),
            {"d": report_date},
        ).all()


def _history_windows(panel: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    """``n`` random 21-day windows of the training history (in-sample)."""
    days = load_drift_config().current_window_days
    dates = np.array(sorted(panel["trade_date"].unique()))
    picked = np.random.default_rng(123).choice(len(dates) - days + 1, size=n, replace=False)
    by_date = {d: g for d, g in panel.groupby("trade_date")}
    return [pd.concat([by_date[d] for d in dates[s : s + days]]) for s in picked]


def _verdicts(windows, reference, calibration) -> pd.Series:
    cfg = load_drift_config()
    out = []
    for w in windows:
        psi_by, range_by = window_statistics(
            reference,
            w,
            calibration.monitored_columns,
            calibration.range_low,
            calibration.range_high,
            cfg.psi_bins,
        )
        out.append(assess_drift(psi_by, range_by, calibration).verdict)
    return pd.Series(out)


def test_report_is_written_with_the_training_span(engine, model_info, baseline, latest_date):
    _, _, calibration = baseline
    summary = generate_drift_report(engine, as_of_date=latest_date)
    assert summary["verdict"] in VALID_VERDICTS - {"stale"}  # the data is current as of then
    rows = _row(engine, latest_date)
    assert len(rows) == 1
    row = rows[0]
    assert row.overall_verdict == summary["verdict"]
    assert row.reference_start == calibration.train_start
    assert row.reference_end == calibration.train_end
    assert row.current_end == latest_date
    assert {"n_reference", "n_current", "out_of_range_share"} <= set(row.drift_stats)


def test_rerun_is_idempotent_in_content(engine, model_info, latest_date):
    generate_drift_report(engine, as_of_date=latest_date)
    first = _row(engine, latest_date)
    generate_drift_report(engine, as_of_date=latest_date)
    second = _row(engine, latest_date)
    assert len(second) == 1
    assert first == second  # same verdict, statistics and windows, not just the same count


def test_data_that_is_not_current_is_reported_stale(engine, model_info, latest_date):
    later = latest_date + timedelta(days=30)
    summary = generate_drift_report(engine, as_of_date=later)
    assert summary["verdict"] == "stale"
    assert summary["staleness_trading_days"] > load_drift_config().max_staleness_days
    assert summary["assessed_verdict"] in {"ok", "warning", "alert"}  # still recorded
    if summary["artifact_path"]:  # the probe's HTML is not a real report (its DB row is
        Path(summary["artifact_path"]).unlink(missing_ok=True)  # undone by the session restore)


def test_a_thin_window_is_not_scored(engine, model_info):
    # On the first feature date the trailing window holds one day (29 rows) instead of 21
    # (609): far below min_coverage. Scoring it against thresholds learned on full windows
    # would be biased toward false alerts, so it is reported, not assessed.
    with engine.connect() as conn:
        first = conn.execute(text("SELECT min(trade_date) FROM features")).scalar_one()
    summary = generate_drift_report(engine, as_of_date=first)
    assert summary["verdict"] == "insufficient_data"
    assert "expected rows" in summary["reason"]
    assert "assessed_verdict" not in summary


def test_a_drift_config_that_no_longer_matches_the_calibration_is_refused(
    engine, model_info, latest_date, monkeypatch
):
    changed = replace(load_drift_config(), current_window_days=10)
    monkeypatch.setattr(drift, "load_drift_config", lambda: changed)
    with pytest.raises(ValueError, match="differs from the calibration"):
        generate_drift_report(engine, as_of_date=latest_date)


def test_training_history_does_not_alert(baseline):
    # In-sample (the thresholds were learned on this history), but the regression test for
    # the old design, which said "alert" on 100% of these windows. On later data the rate
    # depends heavily on the period (docs/decisions.md, Batch 7), so no out-of-sample bar.
    panel, reference, calibration = baseline
    verdicts = _verdicts(_history_windows(panel, 200), reference, calibration)
    assert (verdicts == "alert").mean() <= 0.05
    assert (verdicts == "ok").mean() >= 0.75


def test_injected_shifts_are_caught(baseline):
    panel, reference, calibration = baseline
    vol_cols = [
        c
        for c in calibration.monitored_columns
        if c.startswith("log_") and "vix" not in c and "index" not in c
    ]
    # x3: 79% alert / 93% flagged on 400 windows, 76% / 89% on these 150 (the windows are
    # fixed by the seed, so this is deterministic); x10: 100% alert. The bars leave margin
    # for that sample-to-sample spread and still fail on any real loss of power.
    windows = _history_windows(panel, 150)
    tripled = _verdicts(
        [w.assign(**{c: w[c] + np.log(3.0) for c in vol_cols}) for w in windows],
        reference,
        calibration,
    )
    assert (tripled == "alert").mean() >= 0.65
    assert (tripled != "ok").mean() >= 0.80
    broken = [w.assign(**{c: w[c] + np.log(10.0) for c in vol_cols}) for w in windows[:40]]
    assert (_verdicts(broken, reference, calibration) == "alert").all()


def test_baseline_is_capped_and_excludes_calendar_features(baseline):
    _, reference, calibration = baseline
    assert len(reference) <= MAX_REFERENCE_ROWS
    assert PREDICTION_COLUMN in reference.columns
    calendar = {f.name for f in load_feature_contract().features if f.group == "calendar"}
    assert calendar.isdisjoint(calibration.monitored_columns)
    assert set(calibration.psi_columns) <= set(calibration.monitored_columns)
