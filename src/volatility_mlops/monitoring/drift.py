"""Drift monitor: frozen baseline vs trailing window (build-plan section 10.2 / Day 22).

Each run compares a trailing window of recent features -- and the Production model's
forecasts on them -- against the model's frozen drift baseline (reference sample +
calibrated thresholds, ``monitoring/reference.py``), decides an overall verdict, renders
an Evidently HTML report, and writes one idempotent row to ``drift_reports``.

Verdicts:

- ``ok`` / ``warning`` / ``alert`` -- from the calibrated thresholds (``calibration.py``).
- ``stale`` -- the current window ends more than ``max_staleness_days`` trading days
  before the report date, so it says nothing about today. The statistics are still
  computed and stored (with the underlying assessment), but the row does not claim to
  describe the current state.
- ``insufficient_data`` -- the current window is too thin to score.

The verdict and the stored ``drift_stats`` come from our own deterministic statistics;
Evidently is used only to render the HTML and is best-effort -- a rendering failure never
changes the verdict or blocks the row from being written.

Run once::

    python -m volatility_mlops.monitoring.drift            # as of today
    python -m volatility_mlops.monitoring.drift --date 2026-09-09
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.ingestion.universe import load_universe
from volatility_mlops.models.registry import get_production_info, load_production_model
from volatility_mlops.monitoring.calibration import PREDICTION_COLUMN, assess_drift
from volatility_mlops.monitoring.psi import load_drift_config, window_statistics
from volatility_mlops.monitoring.reference import load_drift_baseline
from volatility_mlops.trading_calendar import trading_days

log = logging.getLogger(__name__)

# repo_root/src/volatility_mlops/monitoring/drift.py -> parents[3] == repo root
ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "drift"


def build_current_window(
    engine: Engine, feature_cols: list[str], as_of_date: date, window_days: int
) -> pd.DataFrame:
    """Return feature rows for the trailing ``window_days`` trading days up to ``as_of_date``."""
    select_cols = ", ".join(["trade_date", *feature_cols])
    query = text(
        f"""
        WITH recent AS (
            SELECT DISTINCT trade_date FROM features
            WHERE trade_date <= :as_of
            ORDER BY trade_date DESC
            LIMIT :window
        )
        SELECT {select_cols} FROM features
        WHERE trade_date IN (SELECT trade_date FROM recent)
        ORDER BY trade_date
        """
    )
    df = pd.read_sql(
        query,
        engine,
        params={"as_of": as_of_date, "window": window_days},
        parse_dates=["trade_date"],
    )
    df["trade_date"] = df["trade_date"].dt.date
    return df


def staleness_trading_days(window_end: date, report_date: date) -> int:
    """Trading days strictly after ``window_end`` up to and including ``report_date``."""
    return len(trading_days(window_end + timedelta(days=1), report_date))


def render_evidently_html(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], path: Path
) -> str | None:
    """Render an Evidently data-drift report to ``path`` (best-effort; ``None`` on failure)."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        definition = DataDefinition()
        ref_ds = Dataset.from_pandas(reference[columns], data_definition=definition)
        cur_ds = Dataset.from_pandas(current[columns], data_definition=definition)
        snapshot = Report([DataDriftPreset()]).run(cur_ds, ref_ds)
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(path))
        return str(path)
    except Exception:  # noqa: BLE001 -- the HTML is presentation only; the verdict stands
        log.warning(
            "Evidently HTML rendering failed; writing the drift row without it", exc_info=True
        )
        return None


_UPSERT_DRIFT = text(
    """
    INSERT INTO drift_reports
        (report_date, reference_start, reference_end, current_start, current_end,
         drift_stats, overall_verdict, artifact_path)
    VALUES
        (:report_date, :ref_start, :ref_end, :cur_start, :cur_end,
         CAST(:drift_stats AS jsonb), :verdict, :artifact_path)
    ON CONFLICT (report_date) DO UPDATE SET
        reference_start = EXCLUDED.reference_start,
        reference_end   = EXCLUDED.reference_end,
        current_start   = EXCLUDED.current_start,
        current_end     = EXCLUDED.current_end,
        drift_stats     = EXCLUDED.drift_stats,
        overall_verdict = EXCLUDED.overall_verdict,
        artifact_path   = EXCLUDED.artifact_path,
        created_at      = now()
    -- touch the row (and its timestamp) only when a value actually changed: a re-run
    -- with identical inputs leaves the table byte-for-byte unchanged (rule 5)
    WHERE (drift_reports.reference_start, drift_reports.reference_end,
           drift_reports.current_start, drift_reports.current_end, drift_reports.drift_stats,
           drift_reports.overall_verdict, drift_reports.artifact_path)
          IS DISTINCT FROM
          (EXCLUDED.reference_start, EXCLUDED.reference_end, EXCLUDED.current_start,
           EXCLUDED.current_end, EXCLUDED.drift_stats, EXCLUDED.overall_verdict,
           EXCLUDED.artifact_path)
    """
)


def _round(values: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 6) for k, v in values.items()}


def generate_drift_report(engine: Engine, as_of_date: date | None = None) -> dict[str, Any]:
    """Run the drift monitor once and upsert a ``drift_reports`` row.

    Args:
        engine: Application-database engine.
        as_of_date: Report date and upper bound on the current window; today if omitted.

    Returns:
        A summary dict (report_date, verdict, reason, per-column statistics, counts,
        staleness, artifact_path).

    Raises:
        RuntimeError: If there is no Production model to supply the baseline and forecasts.
        ValueError: If ``drift.yml``'s window length or PSI bins differ from those the
            model's thresholds were calibrated with (they would not mean the same thing).
    """
    info = get_production_info()
    if not info:
        raise RuntimeError("no Production model; cannot compute drift against a reference")

    config = load_drift_config()
    feature_cols = load_feature_contract().feature_names()
    report_date = as_of_date or date.today()
    model = load_production_model()

    def predict(rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(model.predict(rows[feature_cols]), dtype=float)

    reference, calibration = load_drift_baseline(info)
    calibrated = (calibration.window_days, calibration.psi_bins)
    if calibrated != (config.current_window_days, config.psi_bins):
        raise ValueError(
            f"drift.yml (window {config.current_window_days}, bins {config.psi_bins}) differs "
            f"from the calibration of model v{info.get('version')} (window {calibrated[0]}, "
            f"bins {calibrated[1]}); re-register the model to recalibrate"
        )
    current = build_current_window(engine, feature_cols, report_date, config.current_window_days)
    cur_start = current["trade_date"].min() if not current.empty else None
    cur_end = current["trade_date"].max() if not current.empty else None

    stats: dict[str, Any] = {
        "n_reference": len(reference),
        "n_current": len(current),
        "model_version": str(info.get("version")),
        "staleness_trading_days": (
            staleness_trading_days(cur_end, report_date) if cur_end is not None else None
        ),
        # A window inside the model's training period is "seen" data: no drift is expected.
        "window_overlaps_training": bool(
            cur_start is not None and cur_start <= calibration.train_end
        ),
    }
    artifact_path: str | None = None
    expected_rows = len(load_universe().members) * config.current_window_days
    stats["expected_rows"] = expected_rows
    if len(current) < config.min_coverage * expected_rows:
        verdict, reason = (
            "insufficient_data",
            f"current window has {len(current)} of {expected_rows} expected rows "
            f"(below min_coverage {config.min_coverage:.0%})",
        )
    else:
        current = current.assign(**{PREDICTION_COLUMN: predict(current)})
        psi_by, range_by = window_statistics(
            reference,
            current,
            calibration.monitored_columns,
            calibration.range_low,
            calibration.range_high,
            config.psi_bins,
        )
        assessment = assess_drift(psi_by, range_by, calibration)
        verdict, reason = assessment.verdict, assessment.reason
        stats.update(
            {
                "assessed_verdict": assessment.verdict,
                "psi": _round({c: psi_by[c] for c in calibration.psi_columns}),
                "out_of_range_share": _round(range_by),
                "columns_warning": assessment.columns_warning,
                "columns_alert": assessment.columns_alert,
                "share_drifting": round(assessment.share_drifting, 6),
                "prediction_drift": assessment.prediction_drift,
            }
        )
        if stats["staleness_trading_days"] > config.max_staleness_days:
            verdict = "stale"
            reason = (
                f"current window ends {cur_end}, {stats['staleness_trading_days']} trading days "
                f"before {report_date}; underlying assessment: {assessment.verdict} ({reason})"
            )
        artifact_path = render_evidently_html(
            reference,
            current,
            calibration.monitored_columns,
            ARTIFACT_DIR / f"drift_{report_date.isoformat()}.html",
        )

    with engine.begin() as conn:
        conn.execute(
            _UPSERT_DRIFT,
            {
                "report_date": report_date,
                # The reference describes the model's whole training period, not the sample.
                "ref_start": calibration.train_start,
                "ref_end": calibration.train_end,
                "cur_start": cur_start,
                "cur_end": cur_end,
                "drift_stats": json.dumps(stats),
                "verdict": verdict,
                "artifact_path": artifact_path,
            },
        )

    return {
        "report_date": report_date.isoformat(),
        "verdict": verdict,
        "reason": reason,
        "artifact_path": artifact_path,
        **stats,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the drift monitor once for the given (or current) date."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Generate a drift report for one date.")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="as-of date YYYY-MM-DD; default today"
    )
    args = parser.parse_args(argv)
    summary = generate_drift_report(get_engine(), as_of_date=args.date)
    print(
        f"drift {summary['report_date']}: {summary['verdict']}\n"
        f"  {summary.get('reason', '')}\n"
        f"  report: {summary.get('artifact_path')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
