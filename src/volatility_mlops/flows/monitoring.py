"""Prefect monitoring flow (build-plan sections 9.1 / 10, Day 24).

The monitoring half of the daily run, also runnable on its own::

    drift report (leading) -> resolve matured predictions -> rolling metrics (lagging)
        -> evaluate alert rules

* **Drift** compares the trailing 21-day window with the Production model's frozen
  training reference (``monitoring/drift.py``).
* **Resolve + metrics** score the predictions made ~21 trading days ago and recompute
  the rolling 63-day error series (``monitoring/resolve.py``, ``performance.py``).
* **Alerts** judge the three outputs plus the date's data-quality results
  (``monitoring/alerts.py``). Alerts only record and recommend; nothing here retrains.

Every step is an idempotent upsert, so re-running a date changes nothing. A failure in
any step fails the flow, and the failure hook writes a ``flow_failure`` alert.

The daily inference flow calls this as its last step. Run once::

    python -m volatility_mlops.flows.monitoring --date 2026-09-09
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from typing import Any

from prefect import flow, task

from volatility_mlops.db.engine import get_engine
from volatility_mlops.monitoring.alerts import evaluate_alerts, record_flow_failure
from volatility_mlops.monitoring.drift import generate_drift_report
from volatility_mlops.monitoring.performance import update_performance_metrics
from volatility_mlops.monitoring.resolve import resolve_outcomes

log = logging.getLogger(__name__)


def record_failure_hook(flow: Any, flow_run: Any, state: Any) -> None:  # noqa: ANN401
    """Prefect ``on_failure``/``on_crashed`` hook: a ``flow_failure`` alert, then the date's alerts.

    Crashed covers a run killed from outside (SIGTERM, a dead worker), which ``on_failure``
    does not see. A cancelled run is a deliberate operator action and is not an alert.

    The failure row needs only the database. Evaluating the other rules afterwards is
    best effort (it surfaces e.g. the data-quality failure that halted the run), and its
    own failure -- say the registry is the thing that is down -- is logged, never raised,
    so the hook cannot hide the original error.
    """
    run_date = (flow_run.parameters or {}).get("as_of_date") or date.today()
    if isinstance(run_date, str):
        run_date = date.fromisoformat(run_date)
    engine = get_engine()
    record_flow_failure(engine, flow.name, run_date, state.message or "failed")
    try:
        evaluate_alerts(engine, run_date)
    except Exception:  # noqa: BLE001 -- best effort, see docstring
        log.exception("alert evaluation after %s failure also failed", flow.name)


@task
def drift_step(as_of_date: date) -> str:
    """Write the drift report for the date; returns its verdict."""
    return str(generate_drift_report(get_engine(), as_of_date)["verdict"])


@task
def resolve_step(as_of_date: date) -> int:
    """Score every prediction whose 21-day outcome has now been observed."""
    return resolve_outcomes(get_engine(), as_of_date)


@task
def performance_step() -> int:
    """Recompute the rolling error series from resolved outcomes."""
    return int(update_performance_metrics(get_engine())["points"])


@task
def alerts_step(as_of_date: date) -> dict[str, Any]:
    """Evaluate the alert rules for the date and write the alert rows."""
    summary = evaluate_alerts(get_engine(), as_of_date)
    return {
        "accuracy_status": summary["accuracy_status"],
        "alerts": [(a.severity, a.signal, a.subject) for a in summary["alerts"]],
    }


@flow(name="daily-monitoring", on_failure=[record_failure_hook], on_crashed=[record_failure_hook])
def daily_monitoring(as_of_date: date | None = None) -> dict[str, Any]:
    """Run drift -> resolve -> metrics -> alerts for one date; returns a summary."""
    as_of = as_of_date or date.today()
    verdict = drift_step(as_of)
    resolved = resolve_step(as_of)
    points = performance_step()
    alerts = alerts_step(as_of)
    return {
        "as_of_date": as_of.isoformat(),
        "drift_verdict": verdict,
        "resolved": resolved,
        "metric_points": points,
        **alerts,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the monitoring flow once for the given (or current) date."""
    parser = argparse.ArgumentParser(description="Run the daily monitoring flow once.")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="as-of date YYYY-MM-DD; default today"
    )
    args = parser.parse_args(argv)
    s = daily_monitoring(as_of_date=args.date)
    print(
        f"daily-monitoring {s['as_of_date']}: drift {s['drift_verdict']}, "
        f"{s['resolved']} outcomes resolved, {s['metric_points']} metric points"
    )
    print(f"  accuracy: {s['accuracy_status']}")
    for severity, signal, subject in s["alerts"]:
        print(f"  {severity.upper():7s} {signal:12s} {subject}")
    if not s["alerts"]:
        print("  no alerts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
