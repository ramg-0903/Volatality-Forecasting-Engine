"""Alert rules: turn monitoring output into warning/alert rows (build-plan 9.4 / 10.4, Day 24).

Monitoring already produces three kinds of evidence; this module only *judges* them:

- **Drift** (``drift_reports``, the leading indicator). A warning when the latest report's
  assessed verdict is warning or alert; an alert only when the assessed verdict was
  "alert" on ``sustained_sessions`` consecutive trading days of NEW data (distinct window
  ends), so one odd day or a stalled feed repeating the same window never escalates. The
  assessed verdict is the one under "stale": a stale report still says what the last data
  showed, and separately raises a ``drift_blind`` warning (the monitor cannot see today).
- **Accuracy** (``performance_metrics``, the lagging confirmation, ~21 sessions behind).
  The rolling 63-day MAE of the Production version's LIVE predictions over that version's
  own validation MAE: warning at ``warning_ratio``, alert at ``alert_ratio`` on
  ``alert_sustained_points`` consecutive points. Backfill points are in-sample and never
  alert. A version without live points yet is reported as "not yet measurable", never
  judged with another version's errors.
- **Calibration** (the same series' Mincer-Zarnowitz slope): a warning when it stays
  outside ``[slope_low, slope_high]`` for ``sustained_points`` points. Never an alert: over
  63 days the slope is noisy (0.73-1.37 in v1's normal validation quarters).
- **Data quality** (``data_quality_results`` of the as-of date, latest run per check): a
  failed warn-level check is a warning; a failed error-level check (it halted the flow) is
  an alert.
- **Flow failure**: written directly by the flows' failure hook (:func:`record_flow_failure`).

An alert never retrains anything: it records what happened and recommends a look. Spec
10.3: "if drift fires and error has not moved yet, I investigate rather than retrain
blindly".

Rows are keyed ``(alert_date, signal, subject)``. Evaluating a date writes exactly the
alerts that hold for it: changed rows are updated, rows that no longer hold are deleted
(e.g. after a data correction), unchanged rows are not touched -- an identical re-run
leaves the table unchanged (rule 5). Flow-failure rows are never deleted by evaluation.

Run once::

    python -m volatility_mlops.monitoring.alerts --date 2026-09-09
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.target import HORIZON
from volatility_mlops.models.registry import (
    get_production_info,
    get_version_info,
    model_validation_mae,
)
from volatility_mlops.monitoring.performance import load_performance_config
from volatility_mlops.paths import CONFIG_DIR
from volatility_mlops.quality.runner import load_quality_config
from volatility_mlops.trading_calendar import add_trading_days

log = logging.getLogger(__name__)

ALERTS_CONFIG_PATH = CONFIG_DIR / "alerts.yml"

#: Signals written by :func:`evaluate_alerts`; ``flow_failure`` is written by the hook.
EVALUATED_SIGNALS = ("drift", "drift_blind", "performance", "calibration", "data_quality")

_INVESTIGATE = "investigate before retraining (alerts never retrain automatically)"


@dataclass(frozen=True)
class AlertConfig:
    """Alert thresholds from ``config/alerts.yml``."""

    drift_sustained_sessions: int
    warning_ratio: float
    alert_ratio: float
    alert_sustained_points: int
    slope_low: float
    slope_high: float
    slope_sustained_points: int


def load_alert_config(path: Path = ALERTS_CONFIG_PATH) -> AlertConfig:
    """Load alert thresholds from ``alerts.yml``."""
    data = yaml.safe_load(path.read_text())
    return AlertConfig(
        drift_sustained_sessions=int(data["drift"]["sustained_sessions"]),
        warning_ratio=float(data["performance"]["warning_ratio"]),
        alert_ratio=float(data["performance"]["alert_ratio"]),
        alert_sustained_points=int(data["performance"]["alert_sustained_points"]),
        slope_low=float(data["calibration"]["slope_low"]),
        slope_high=float(data["calibration"]["slope_high"]),
        slope_sustained_points=int(data["calibration"]["sustained_points"]),
    )


@dataclass(frozen=True)
class Alert:
    """One warning/alert row (before it gets its date)."""

    signal: str
    subject: str
    severity: str  # warning | alert
    message: str
    observed: float | None = None
    threshold: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Pure rules
# --------------------------------------------------------------------------------------
def drift_alerts(reports: pd.DataFrame, subject: str, config: AlertConfig) -> list[Alert]:
    """Judge the drift reports up to the as-of date (pure).

    Args:
        reports: Drift reports with ``report_date``, ``overall_verdict``,
            ``assessed_verdict`` (``None`` when nothing was assessed), ``current_end`` and
            ``model_version``, for report dates up to and including the as-of date. The
            latest row is today's report.
        subject: What the alert is about (the model version).
        config: Alert thresholds.

    "Sustained" counts consecutive trading sessions of NEW data assessed against the SAME
    model version: reports are collapsed to one per window end (the latest), so a report
    filed on a holiday or by a stalled feed -- which re-assesses the previous session's
    window -- neither adds a session nor breaks the run, and reports assessed against a
    different version (before a promotion) never count.

    Returns:
        At most one ``drift_blind`` and one ``drift`` alert.
    """
    if reports.empty:
        return []
    reports = reports.sort_values("report_date")
    today = reports.iloc[-1]
    out: list[Alert] = []
    if today["overall_verdict"] in ("stale", "insufficient_data"):
        out.append(
            Alert(
                "drift_blind",
                subject,
                "warning",
                f"drift monitor cannot assess current data ({today['overall_verdict']}); "
                f"window ends {today['current_end']}",
                details={"verdict": today["overall_verdict"]},
            )
        )
    assessed = today["assessed_verdict"]
    if assessed not in ("warning", "alert"):
        return out

    n = config.drift_sustained_sessions
    streak = _alert_sessions(reports, today)
    sustained = streak >= n
    out.append(
        Alert(
            "drift",
            subject,
            "alert" if sustained else "warning",
            (
                f"input drift sustained {n} sessions (assessed 'alert' each day through "
                f"{today['current_end']}); {_INVESTIGATE}"
                if sustained
                else f"input drift assessed '{assessed}' on window ending "
                f"{today['current_end']} ({streak}/{n} consecutive alert sessions)"
            ),
            observed=float(streak),
            threshold=float(n),
            details={"assessed_verdict": assessed, "report_date": str(today["report_date"])},
        )
    )
    return out


def _alert_sessions(reports: pd.DataFrame, today: pd.Series) -> int:
    """Consecutive trading sessions, ending at today's window, assessed 'alert'."""
    same = reports[reports["model_version"] == today["model_version"]]
    by_end = same.dropna(subset=["current_end"]).groupby("current_end").last()
    streak, after = 0, None
    for end, row in by_end.sort_index(ascending=False).iterrows():
        if row["assessed_verdict"] != "alert":
            break
        if after is not None and add_trading_days(end, 1) != after:
            break  # a session of data is missing: the run is broken
        streak, after = streak + 1, end
    return streak


def _streak(flags: pd.Series) -> int:
    """Number of consecutive True values at the end of ``flags``."""
    return int(flags.iloc[::-1].cummin().sum()) if len(flags) else 0


def performance_alerts(
    series: pd.DataFrame, baseline_mae: float, subject: str, config: AlertConfig
) -> list[Alert]:
    """Judge one version's live rolling series against its validation baseline (pure).

    Args:
        series: The version's LIVE rolling points up to the as-of date: ``metric_date``,
            ``mae``, ``mz_slope``. Empty when nothing is measurable yet.
        baseline_mae: The version's validation MAE (mean over its walk-forward folds).
        subject: The model version label.
        config: Alert thresholds.

    Returns:
        At most one ``performance`` and one ``calibration`` alert.
    """
    if series.empty:
        return []
    series = series.sort_values("metric_date")
    latest = series.iloc[-1]
    ratio = series["mae"].astype(float) / baseline_mae
    out: list[Alert] = []

    k = config.alert_sustained_points
    alert_streak = _streak(ratio >= config.alert_ratio)
    if alert_streak >= k:
        out.append(
            Alert(
                "performance",
                subject,
                "alert",
                f"rolling MAE {ratio.iloc[-1]:.2f}x the validation baseline, >= "
                f"{config.alert_ratio:.2f}x for {alert_streak} consecutive points through "
                f"{latest['metric_date']}; {_INVESTIGATE}",
                observed=float(ratio.iloc[-1]),
                threshold=config.alert_ratio,
                details={"baseline_mae": baseline_mae, "mae": float(latest["mae"])},
            )
        )
    elif ratio.iloc[-1] >= config.warning_ratio:
        out.append(
            Alert(
                "performance",
                subject,
                "warning",
                f"rolling MAE {ratio.iloc[-1]:.2f}x the validation baseline on "
                f"{latest['metric_date']} (warning at {config.warning_ratio:.2f}x)",
                observed=float(ratio.iloc[-1]),
                threshold=config.warning_ratio,
                details={"baseline_mae": baseline_mae, "mae": float(latest["mae"])},
            )
        )

    slope = series["mz_slope"].astype(float)
    outside = (slope < config.slope_low) | (slope > config.slope_high)
    direction = (
        "under-react (realized vol moves more than they do)"
        if slope.iloc[-1] > 1
        else "over-react (realized vol moves less than they do)"
    )
    slope_streak = _streak(outside)
    if slope_streak >= config.slope_sustained_points:
        out.append(
            Alert(
                "calibration",
                subject,
                "warning",
                f"Mincer-Zarnowitz slope {slope.iloc[-1]:.2f} outside "
                f"[{config.slope_low}, {config.slope_high}] for {slope_streak} consecutive "
                f"points through {latest['metric_date']}: forecasts "
                f"{direction}",
                observed=float(slope.iloc[-1]),
                threshold=config.slope_high if slope.iloc[-1] > 1 else config.slope_low,
            )
        )
    return out


def quality_alerts(results: pd.DataFrame, severities: dict[str, str]) -> list[Alert]:
    """Judge the as-of date's data-quality results, one alert per failed check (pure).

    Args:
        results: The latest result per check for the date: ``check_name``, ``passed``,
            ``observed_value``, ``threshold``.
        severities: Check name -> ``error`` or ``warn`` (from ``quality.yml``).
    """

    def number(value: Any) -> float | None:  # noqa: ANN401
        return None if pd.isna(value) else float(value)

    out = []
    for r in results.to_dict("records"):
        if r["passed"]:
            continue
        name = str(r["check_name"])
        blocking = severities.get(name) == "error"
        out.append(
            Alert(
                "data_quality",
                name,
                "alert" if blocking else "warning",
                f"data-quality check {name} failed"
                + (" (error severity: the daily flow was halted)" if blocking else ""),
                observed=number(r["observed_value"]),
                threshold=number(r["threshold"]),
            )
        )
    return out


# --------------------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------------------
_UPSERT_ALERT = text(
    """
    INSERT INTO alerts
        (alert_date, signal, subject, severity, observed, threshold, message, details)
    VALUES
        (:alert_date, :signal, :subject, :severity, :observed, :threshold, :message,
         CAST(:details AS jsonb))
    ON CONFLICT (alert_date, signal, subject) DO UPDATE SET
        severity   = EXCLUDED.severity,
        observed   = EXCLUDED.observed,
        threshold  = EXCLUDED.threshold,
        message    = EXCLUDED.message,
        details    = EXCLUDED.details,
        updated_at = now()
    -- touch the row only when something changed: an identical re-run is a no-op (rule 5)
    WHERE (alerts.severity, alerts.observed, alerts.threshold, alerts.message, alerts.details)
          IS DISTINCT FROM
          (EXCLUDED.severity, EXCLUDED.observed, EXCLUDED.threshold, EXCLUDED.message,
           EXCLUDED.details)
    """
)

# Evaluated signals for the date that no longer hold are removed (flow failures are kept).
_DELETE_STALE = text(
    """
    DELETE FROM alerts
    WHERE alert_date = :alert_date AND signal = ANY(:signals)
      AND NOT ((signal, subject) IN (SELECT * FROM unnest(
          CAST(:keep_signals AS text[]), CAST(:keep_subjects AS text[]))))
    """
)


def _record(alert_date: date, a: Alert) -> dict[str, Any]:
    row = asdict(a)
    return {**row, "alert_date": alert_date, "details": json.dumps(row["details"], sort_keys=True)}


def write_alerts(engine: Engine, alert_date: date, alerts: list[Alert]) -> None:
    """Make the evaluated alerts of ``alert_date`` exactly ``alerts`` (idempotent)."""
    with engine.begin() as conn:
        conn.execute(
            _DELETE_STALE,
            {
                "alert_date": alert_date,
                "signals": list(EVALUATED_SIGNALS),
                "keep_signals": [a.signal for a in alerts],
                "keep_subjects": [a.subject for a in alerts],
            },
        )
        if alerts:
            conn.execute(_UPSERT_ALERT, [_record(alert_date, a) for a in alerts])


def record_flow_failure(engine: Engine, flow_name: str, run_date: date, message: str) -> None:
    """Write (or update) the ``flow_failure`` alert of ``flow_name`` for ``run_date``."""
    alert = Alert("flow_failure", flow_name, "alert", f"flow {flow_name} failed: {message}")
    with engine.begin() as conn:
        conn.execute(_UPSERT_ALERT, [_record(run_date, alert)])


#: Reports read back for the "sustained" run; generous, since holiday and stalled-feed
#: reports repeat a window end and are collapsed (alerts.drift_alerts).
_DRIFT_LOOKBACK_REPORTS = 60


def _drift_reports(engine: Engine, as_of: date) -> pd.DataFrame:
    """Recent drift reports up to ``as_of`` -- or none, if ``as_of`` has no report.

    Drift is judged only on the date's own report: when the drift step did not run (the
    flow halted earlier), yesterday's verdict must not be re-filed under today's date.
    """
    df = pd.read_sql(
        text(
            """
            SELECT report_date, overall_verdict, current_end,
                   drift_stats->>'assessed_verdict' AS assessed_verdict,
                   drift_stats->>'model_version' AS model_version
            FROM drift_reports WHERE report_date <= :as_of
            ORDER BY report_date DESC LIMIT :n
            """
        ),
        engine,
        params={"as_of": as_of, "n": _DRIFT_LOOKBACK_REPORTS},
    )
    for col in ("report_date", "current_end"):
        df[col] = pd.to_datetime(df[col]).dt.date
    return df if (df["report_date"] == as_of).any() else df.iloc[0:0]


def _live_series(engine: Engine, info: dict[str, Any], as_of: date) -> pd.DataFrame:
    """The version's live rolling points that EXISTED on ``as_of``.

    A point dated ``metric_date`` M closes a window of forecasts made up to M, so it can
    only be computed once M's forecast is scored, ``HORIZON`` sessions later. Keeping only
    points with M + HORIZON <= as_of makes re-evaluating a past date see what that date
    saw, not outcomes that arrived afterwards.
    """
    df = pd.read_sql(
        text(
            """
            SELECT metric_date, mae, mz_slope FROM performance_metrics
            WHERE model_name = :name AND model_version = :version AND source = 'live'
              AND metric_date <= :as_of
            ORDER BY metric_date
            """
        ),
        engine,
        params={"name": info["name"], "version": str(info["version"]), "as_of": as_of},
    )
    df["metric_date"] = pd.to_datetime(df["metric_date"]).dt.date
    matured = [add_trading_days(m, HORIZON) <= as_of for m in df["metric_date"]]
    return df[matured].reset_index(drop=True)


def _resolved_live_dates(engine: Engine, info: dict[str, Any], as_of: date) -> int:
    with engine.connect() as conn:
        return int(
            conn.execute(
                text(
                    "SELECT count(DISTINCT p.as_of_date) FROM prediction_outcomes o "
                    "JOIN predictions p USING (prediction_id) WHERE p.source = 'live' "
                    "AND p.model_name = :name AND p.model_version = :version "
                    "AND p.resolves_on <= :as_of"
                ),
                {"name": info["name"], "version": str(info["version"]), "as_of": as_of},
            ).scalar_one()
        )


def _quality_results(engine: Engine, as_of: date) -> pd.DataFrame:
    return pd.read_sql(
        text(
            """
            SELECT DISTINCT ON (check_name) check_name, passed, observed_value, threshold
            FROM data_quality_results WHERE run_date = :as_of
            ORDER BY check_name, id DESC
            """
        ),
        engine,
        params={"as_of": as_of},
    )


def evaluate_alerts(
    engine: Engine, as_of: date, config: AlertConfig | None = None
) -> dict[str, Any]:
    """Evaluate every rule for ``as_of`` and write the resulting alert rows.

    The model version judged is the one the date's drift report was assessed against
    (the version in Production when that day's monitoring ran), so re-evaluating a date
    after a promotion still judges the model that was live on it. Without a report for
    the date, it is the current Production version.

    Returns:
        A summary: the alerts written and the accuracy status of that version
        (``measurable``, or why not: no Production model, no baseline, or k/N dates).
    """
    cfg = config or load_alert_config()
    alerts: list[Alert] = []
    reports = _drift_reports(engine, as_of)
    info = get_production_info()
    version_on_date = None if reports.empty else reports.iloc[0]["model_version"]
    if info and version_on_date and str(version_on_date) != str(info["version"]):
        info = get_version_info(str(version_on_date))
    status: str
    if not info:
        status = "no Production model"
    else:
        subject = f"{info['name']} v{info['version']}"
        alerts += drift_alerts(reports, subject, cfg)
        baseline = model_validation_mae(info)
        series = _live_series(engine, info, as_of)
        if baseline is None:
            status = f"{subject} has no validation baseline; accuracy cannot be judged"
        elif series.empty:
            needed = load_performance_config().rolling_window_days
            status = (
                f"{subject}: not yet measurable "
                f"({_resolved_live_dates(engine, info, as_of)}/{needed} live dates resolved)"
            )
        else:
            status = "measurable"
            alerts += performance_alerts(series, baseline, subject, cfg)

    severities = {name: c["severity"] for name, c in load_quality_config()["checks"].items()}
    alerts += quality_alerts(_quality_results(engine, as_of), severities)

    write_alerts(engine, as_of, alerts)
    for a in alerts:
        log.warning("%s [%s] %s: %s", a.severity.upper(), a.signal, a.subject, a.message)
    return {"alert_date": as_of.isoformat(), "accuracy_status": status, "alerts": alerts}


def main(argv: list[str] | None = None) -> int:
    """Evaluate the alert rules once for the given (or current) date."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Evaluate the alert rules for one date.")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="as-of date YYYY-MM-DD; default today"
    )
    args = parser.parse_args(argv)
    summary = evaluate_alerts(get_engine(), args.date or date.today())
    print(f"alerts {summary['alert_date']}: {len(summary['alerts'])} written")
    print(f"  accuracy: {summary['accuracy_status']}")
    for a in summary["alerts"]:
        print(f"  {a.severity.upper():7s} {a.signal:12s} {a.subject}: {a.message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
