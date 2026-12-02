"""Drift monitor: frozen reference vs trailing window (build-plan section 10.2 / Day 22).

Each run compares the current Production model's frozen training reference against a
trailing window of recent features, computes PSI per feature and on the forecast
distribution, decides an overall verdict, renders an Evidently HTML report, and writes
one idempotent row to ``drift_reports``.

The verdict and the stored ``drift_stats`` come from our own deterministic PSI
(``monitoring/psi.py``); Evidently is used only to render the HTML and is best-effort --
a rendering failure never changes the verdict or blocks the row from being written.

The resolve-matured-labels and rolling-error steps (the lagging, label-dependent half of
monitoring) are Day 23; alert thresholds and the drift-injection demo are Day 24.

Run once::

    python -m volatility_mlops.monitoring.drift            # as of today
    python -m volatility_mlops.monitoring.drift --date 2026-09-09
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.features.contract import load_feature_contract
from volatility_mlops.models.registry import get_production_info, load_production_model
from volatility_mlops.monitoring.psi import assess_drift, feature_psi, load_drift_config, psi
from volatility_mlops.monitoring.reference import load_reference

log = logging.getLogger(__name__)

# repo_root/src/volatility_mlops/monitoring/drift.py -> parents[3] == repo root
ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "drift"


def build_current_window(
    engine: Engine, feature_cols: list[str], as_of_date: date | None, window_days: int
) -> pd.DataFrame:
    """Return feature rows for the trailing ``window_days`` trading days up to ``as_of_date``."""
    select_cols = ", ".join(["trade_date", *feature_cols])
    query = text(
        f"""
        WITH recent AS (
            SELECT DISTINCT trade_date FROM features
            WHERE (:as_of IS NULL OR trade_date <= :as_of)
            ORDER BY trade_date DESC
            LIMIT :window
        )
        SELECT {select_cols} FROM features
        WHERE trade_date IN (SELECT trade_date FROM recent)
        ORDER BY trade_date
        """
    )
    params = {"as_of": as_of_date, "window": window_days}
    df = pd.read_sql(query, engine, params=params, parse_dates=["trade_date"])
    df["trade_date"] = df["trade_date"].dt.date
    return df


def render_evidently_html(
    reference: pd.DataFrame, current: pd.DataFrame, feature_cols: list[str], path: Path
) -> str | None:
    """Render an Evidently data-drift report to ``path`` (best-effort; ``None`` on failure)."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        definition = DataDefinition()
        ref_ds = Dataset.from_pandas(reference[feature_cols], data_definition=definition)
        cur_ds = Dataset.from_pandas(current[feature_cols], data_definition=definition)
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
    """
)


def _span(df: pd.DataFrame) -> tuple[date | None, date | None]:
    """Min/max ``trade_date`` of a frame, or ``(None, None)`` if empty."""
    if df.empty:
        return None, None
    return df["trade_date"].min(), df["trade_date"].max()


def generate_drift_report(engine: Engine, as_of_date: date | None = None) -> dict[str, Any]:
    """Run the drift monitor once and upsert a ``drift_reports`` row.

    Args:
        engine: Application-database engine.
        as_of_date: Upper bound on the current window; the latest data is used if omitted.

    Returns:
        A summary dict (report_date, verdict, share_drifting, prediction_psi, counts,
        artifact_path).

    Raises:
        RuntimeError: If there is no Production model to supply the reference and forecasts.
    """
    info = get_production_info()
    if not info:
        raise RuntimeError("no Production model; cannot compute drift against a reference")

    config = load_drift_config()
    feature_cols = load_feature_contract().feature_names()
    report_date = as_of_date or date.today()

    reference = load_reference(engine, info, feature_cols)
    current = build_current_window(engine, feature_cols, as_of_date, config.current_window_days)
    ref_start, ref_end = _span(reference)
    cur_start, cur_end = _span(current)

    # Too thin a current window: record the gap, do not score noise.
    stats: dict[str, Any]
    if len(current) < config.min_observations:
        stats = {"n_reference": len(reference), "n_current": len(current)}
        verdict, reason, artifact_path = (
            "insufficient_data",
            "current window below min_observations",
            None,
        )
    else:
        per_feature = feature_psi(reference, current, feature_cols, config.psi_bins)

        model = load_production_model()
        pred_ref = np.asarray(model.predict(reference[feature_cols]), dtype=float)
        pred_cur = np.asarray(model.predict(current[feature_cols]), dtype=float)
        prediction_psi = psi(pred_ref, pred_cur, bins=config.psi_bins)

        assessment = assess_drift(per_feature, prediction_psi, config)
        verdict, reason = assessment.verdict, assessment.reason
        artifact_path = render_evidently_html(
            reference, current, feature_cols, ARTIFACT_DIR / f"drift_{report_date.isoformat()}.html"
        )
        stats = {
            "per_feature_psi": {k: round(v, 6) for k, v in per_feature.items()},
            "prediction_psi": round(prediction_psi, 6),
            "share_drifting": round(assessment.share_drifting, 6),
            "features_warning": assessment.features_warning,
            "features_alert": assessment.features_alert,
            "n_reference": len(reference),
            "n_current": len(current),
        }

    with engine.begin() as conn:
        conn.execute(
            _UPSERT_DRIFT,
            {
                "report_date": report_date,
                "ref_start": ref_start,
                "ref_end": ref_end,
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
