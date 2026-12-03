"""One-off repairs for rows and models written before a fix (idempotent).

1. ``resolves_on`` (Day 23 follow-up, ``make repair-resolves-on``).

Predictions written before ``trading_calendar.py`` existed had ``resolves_on`` computed
with a Mon-Fri business-day count that ignored market holidays, so on most rows it was
1-5 calendar days early (and sometimes landed on a closed day, e.g. MLK Day). This
recomputes every row's ``resolves_on`` as the trading day ``horizon_days`` sessions after
its ``as_of_date`` and updates only rows that differ.

Idempotent: a second run changes nothing. Outcomes already in ``prediction_outcomes`` stay
valid -- the resolver also required the realized label to be observable, so none was
scored early.

2. The ``train_end`` model-version tag (monitoring review, ``make repair-train-end``).
The live prediction writer refuses forecasts it cannot prove are out of sample, using the
``train_end`` tag set at registration. A version registered before the tag existed gets
it from the training span recorded in its drift calibration artifact
(``reference/drift_calibration.json``), which was computed from that version's training
panel -- never from today's data, which may extend past what the model saw.

Run once::

    python -m volatility_mlops.monitoring.repair              # resolves_on
    python -m volatility_mlops.monitoring.repair --train-end  # Production model's tag
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from mlflow.tracking import MlflowClient
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.models.registry import TRAIN_END_TAG, get_production_info
from volatility_mlops.models.tracking import configure_mlflow
from volatility_mlops.monitoring.reference import (
    CALIBRATION_FILENAME,
    download_reference_artifact,
)
from volatility_mlops.trading_calendar import add_trading_days

log = logging.getLogger(__name__)

_SELECT = text("SELECT prediction_id, as_of_date, horizon_days, resolves_on FROM predictions")
_UPDATE = text("UPDATE predictions SET resolves_on = :resolves_on WHERE prediction_id = :id")


def repair_resolves_on(engine: Engine) -> int:
    """Recompute ``resolves_on`` from the trading calendar; return the number of rows changed."""
    rows = pd.read_sql(_SELECT, engine)
    if rows.empty:
        return 0
    rows["correct"] = [
        add_trading_days(d, int(h))
        for d, h in zip(rows["as_of_date"], rows["horizon_days"], strict=True)
    ]
    stale = rows[rows["correct"] != rows["resolves_on"]]
    if stale.empty:
        log.info("repair: every resolves_on already matches the trading calendar")
        return 0
    records = [
        {"id": int(r["prediction_id"]), "resolves_on": r["correct"]}
        for r in stale.to_dict("records")
    ]
    with engine.begin() as conn:
        conn.execute(_UPDATE, records)
    log.info("repair: corrected resolves_on on %d of %d predictions", len(records), len(rows))
    return len(records)


def repair_train_end_tag(info: dict[str, Any]) -> str | None:
    """Tag a model version with ``train_end`` from its drift calibration, if untagged.

    Args:
        info: Registry metadata (``name``, ``version``, ``run_id``, ``tags``).

    Returns:
        The ISO date tagged, or ``None`` if the version was already tagged.

    Raises:
        ValueError: If the version has no calibration artifact to take the span from.
    """
    if (info.get("tags") or {}).get(TRAIN_END_TAG):
        return None
    configure_mlflow()
    path = download_reference_artifact(info["run_id"], CALIBRATION_FILENAME)
    if path is None:
        raise ValueError(
            f"model {info['name']} v{info['version']} has no drift calibration; run "
            "`make drift` once to build it, then repeat this repair"
        )
    train_end = str(json.loads(Path(path).read_text())["train_end"])
    MlflowClient().set_model_version_tag(info["name"], info["version"], TRAIN_END_TAG, train_end)
    return train_end


def main(argv: list[str] | None = None) -> int:
    """Run one repair once (``resolves_on`` by default)."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="One-off idempotent repairs.")
    parser.add_argument(
        "--train-end", action="store_true", help="tag the Production model with train_end"
    )
    args = parser.parse_args(argv)
    if args.train_end:
        info = get_production_info()
        if not info:
            print("no Production model registered.")
            return 1
        tagged = repair_train_end_tag(info)
        print(
            f"tagged {info['name']} v{info['version']} train_end={tagged}."
            if tagged
            else f"{info['name']} v{info['version']} already has train_end."
        )
        return 0
    n = repair_resolves_on(get_engine())
    print(f"repaired resolves_on on {n} predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
