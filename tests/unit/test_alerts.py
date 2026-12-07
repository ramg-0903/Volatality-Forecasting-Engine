"""Unit tests for the alert rules (Day 24): every branch of every rule, on tiny frames."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from volatility_mlops.monitoring.alerts import (
    AlertConfig,
    drift_alerts,
    load_alert_config,
    performance_alerts,
    quality_alerts,
)
from volatility_mlops.trading_calendar import add_trading_days

CFG = AlertConfig(
    drift_sustained_sessions=3,
    warning_ratio=1.2,
    alert_ratio=1.4,
    alert_sustained_points=5,
    slope_low=0.6,
    slope_high=1.4,
    slope_sustained_points=5,
)
START = date(2026, 9, 1)  # a Tuesday


def _sessions(n: int, start: date = START) -> list[date]:
    return [add_trading_days(start, i) for i in range(n)]


def _reports(
    assessed: list[str | None],
    overall: list[str] | None = None,
    ends: list[date] | None = None,
    versions: list[str] | None = None,
    days: list[date] | None = None,
) -> pd.DataFrame:
    days = days or _sessions(len(assessed))
    return pd.DataFrame(
        {
            "report_date": days,
            "overall_verdict": overall or [a or "ok" for a in assessed],
            "assessed_verdict": assessed,
            "current_end": ends or days,
            "model_version": versions or ["1"] * len(assessed),
        }
    )


def _one(alerts, signal):
    found = [a for a in alerts if a.signal == signal]
    assert len(found) <= 1
    return found[0] if found else None


def test_config_file_loads() -> None:
    cfg = load_alert_config()
    assert cfg.alert_ratio > cfg.warning_ratio > 1
    assert cfg.slope_low < 1 < cfg.slope_high


# ---------------------------------------------------------------- drift
def test_drift_no_reports_no_alerts() -> None:
    assert drift_alerts(_reports([])[:0], "m v1", CFG) == []


def test_drift_ok_no_alerts() -> None:
    assert drift_alerts(_reports(["ok", "ok", "ok"]), "m v1", CFG) == []


def test_drift_warning_today_is_warning() -> None:
    a = _one(drift_alerts(_reports(["ok", "ok", "warning"]), "m v1", CFG), "drift")
    assert a is not None and a.severity == "warning"


def test_drift_alert_not_yet_sustained_is_warning() -> None:
    a = _one(drift_alerts(_reports(["ok", "alert", "alert"]), "m v1", CFG), "drift")
    assert a is not None and a.severity == "warning"
    assert a.observed == 2 and a.threshold == 3


def test_drift_alert_sustained_three_sessions_is_alert() -> None:
    a = _one(drift_alerts(_reports(["alert", "alert", "alert"]), "m v1", CFG), "drift")
    assert a is not None and a.severity == "alert"
    assert "retrain" in a.message  # says it does NOT retrain


def test_drift_alert_needs_today_to_be_bad() -> None:
    """Three alerts, then an ok today -> nothing (the episode ended)."""
    assert (
        _one(drift_alerts(_reports(["alert", "alert", "alert", "ok"]), "m", CFG), "drift") is None
    )


def test_drift_repeated_window_does_not_escalate() -> None:
    """A stalled feed re-assessing the same window three times is one session, not three."""
    same = [START] * 3
    reports = _reports(["alert"] * 3, overall=["alert", "stale", "stale"], ends=same)
    a = _one(drift_alerts(reports, "m", CFG), "drift")
    assert a is not None and a.severity == "warning"


def test_drift_gap_in_sessions_does_not_escalate() -> None:
    """Window ends must be consecutive trading sessions."""
    days = _sessions(5)
    ends = [days[0], days[2], days[4]]
    a = _one(drift_alerts(_reports(["alert"] * 3, ends=ends), "m", CFG), "drift")
    assert a is not None and a.severity == "warning"


def test_drift_repeated_then_skipped_window_does_not_escalate() -> None:
    """Ends d0, d0, d2 span three sessions but are only two distinct days of data."""
    days = _sessions(3)
    ends = [days[0], days[0], days[2]]
    a = _one(drift_alerts(_reports(["alert"] * 3, ends=ends), "m", CFG), "drift")
    assert a is not None and a.severity == "warning"


THANKSGIVING = date(2026, 11, 26)  # NYSE closed; the weekday cron still runs


def test_drift_holiday_report_neither_adds_nor_breaks_a_run() -> None:
    """A holiday report re-assesses the previous session's window (not stale: 0 sessions)."""
    days = [date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25), THANKSGIVING]
    ends = days[:3] + [date(2026, 11, 25)]
    on_holiday = _one(
        drift_alerts(_reports(["alert"] * 4, ends=ends, days=days), "m", CFG), "drift"
    )
    assert on_holiday.severity == "alert" and on_holiday.observed == 3
    days2, ends2 = [*days, date(2026, 11, 27)], [*ends, date(2026, 11, 27)]
    after = _one(drift_alerts(_reports(["alert"] * 5, ends=ends2, days=days2), "m", CFG), "drift")
    assert after.severity == "alert" and after.observed == 4  # 23, 24, 25, 27: consecutive


def test_drift_holiday_does_not_delay_an_episode() -> None:
    """Alerts on 24, 25, (holiday re-assessing 25), 27 -> sustained on the 27th."""
    days = [date(2026, 11, 24), date(2026, 11, 25), THANKSGIVING, date(2026, 11, 27)]
    ends = [date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 25), date(2026, 11, 27)]
    a = _one(drift_alerts(_reports(["alert"] * 4, ends=ends, days=days), "m", CFG), "drift")
    assert a.severity == "alert"


def test_drift_run_does_not_carry_across_a_promotion() -> None:
    """Reports assessed against v1 never count towards v2's run."""
    reports = _reports(["alert"] * 3, versions=["1", "1", "2"])
    a = _one(drift_alerts(reports, "m v2", CFG), "drift")
    assert a.severity == "warning" and a.observed == 1


def test_drift_stale_raises_blind_and_still_judges_assessed() -> None:
    reports = _reports(["ok", "ok", "warning"], overall=["ok", "ok", "stale"])
    alerts = drift_alerts(reports, "m", CFG)
    blind = _one(alerts, "drift_blind")
    assert blind is not None and blind.severity == "warning"
    assert _one(alerts, "drift").severity == "warning"


def test_drift_insufficient_data_is_blind_only() -> None:
    reports = _reports(["ok", "ok", None], overall=["ok", "ok", "insufficient_data"])
    alerts = drift_alerts(reports, "m", CFG)
    assert [a.signal for a in alerts] == ["drift_blind"]


def test_drift_unsorted_input_uses_latest_date() -> None:
    reports = _reports(["alert", "alert", "ok"]).iloc[::-1]
    assert _one(drift_alerts(reports, "m", CFG), "drift") is None


# ---------------------------------------------------------- performance
def _series(maes: list[float], slopes: list[float] | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "metric_date": _sessions(len(maes)),
            "mae": maes,
            "mz_slope": slopes or [1.0] * len(maes),
        }
    )


BASE = 0.1


def test_performance_empty_series_no_alerts() -> None:
    assert performance_alerts(_series([])[:0], BASE, "m", CFG) == []


def test_performance_normal_no_alerts() -> None:
    assert performance_alerts(_series([0.10, 0.11, 0.119]), BASE, "m", CFG) == []


def test_performance_warning_at_ratio() -> None:
    a = _one(performance_alerts(_series([0.10, 0.12]), BASE, "m", CFG), "performance")
    assert a is not None and a.severity == "warning"
    assert a.observed == pytest.approx(1.2) and a.threshold == 1.2


def test_performance_one_bad_point_is_warning_not_alert() -> None:
    a = _one(performance_alerts(_series([0.10] * 4 + [0.20]), BASE, "m", CFG), "performance")
    assert a is not None and a.severity == "warning"


def test_performance_four_bad_points_not_alert() -> None:
    a = _one(performance_alerts(_series([0.10] + [0.15] * 4), BASE, "m", CFG), "performance")
    assert a.severity == "warning"


def test_performance_sustained_five_points_is_alert() -> None:
    a = _one(performance_alerts(_series([0.10] + [0.15] * 5), BASE, "m", CFG), "performance")
    assert a is not None and a.severity == "alert" and a.threshold == 1.4


def test_performance_recovered_today_no_alert() -> None:
    maes = [0.15] * 6 + [0.10]
    assert _one(performance_alerts(_series(maes), BASE, "m", CFG), "performance") is None


def test_calibration_sustained_slope_is_warning_only() -> None:
    s = _series([0.10] * 6, slopes=[1.0] + [1.6] * 5)
    a = _one(performance_alerts(s, BASE, "m", CFG), "calibration")
    assert a is not None and a.severity == "warning" and "under-react" in a.message


def test_calibration_low_slope_says_too_high() -> None:
    s = _series([0.10] * 5, slopes=[0.4] * 5)
    a = _one(performance_alerts(s, BASE, "m", CFG), "calibration")
    assert a is not None and "over-react" in a.message and a.threshold == 0.6


def test_calibration_not_sustained_no_alert() -> None:
    s = _series([0.10] * 5, slopes=[1.6, 1.6, 1.0, 1.6, 1.6])
    assert _one(performance_alerts(s, BASE, "m", CFG), "calibration") is None


def test_calibration_inside_band_no_alert() -> None:
    s = _series([0.10] * 6, slopes=[0.61, 1.39, 0.6, 1.4, 1.0, 1.2])
    assert _one(performance_alerts(s, BASE, "m", CFG), "calibration") is None


def test_calibration_band_edges_are_inside() -> None:
    """Exactly 0.6 or 1.4 is still acceptable, even five times in a row."""
    s = _series([0.10] * 5, slopes=[0.6, 1.4, 0.6, 1.4, 0.6])
    assert _one(performance_alerts(s, BASE, "m", CFG), "calibration") is None


# -------------------------------------------------------------- quality
def _results(rows: list[tuple[str, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(n, p, 1.0, 0.5) for n, p in rows],
        columns=["check_name", "passed", "observed_value", "threshold"],
    )


def test_quality_all_pass_no_alerts() -> None:
    assert quality_alerts(_results([("a", True), ("b", True)]), {"a": "error"}) == []


def test_quality_error_failure_is_alert_warn_failure_is_warning() -> None:
    alerts = quality_alerts(
        _results([("blocker", False), ("soft", False), ("fine", True)]),
        {"blocker": "error", "soft": "warn", "fine": "error"},
    )
    by = {a.subject: a.severity for a in alerts}
    assert by == {"blocker": "alert", "soft": "warning"}


def test_quality_null_observed_is_none() -> None:
    df = pd.DataFrame(
        [("a", False, None, None)],
        columns=["check_name", "passed", "observed_value", "threshold"],
    )
    a = quality_alerts(df, {"a": "warn"})[0]
    assert a.observed is None and a.threshold is None
