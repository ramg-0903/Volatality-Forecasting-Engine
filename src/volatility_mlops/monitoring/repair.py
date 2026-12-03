"""Repair ``predictions.resolves_on`` with the NYSE trading calendar (Day 23 follow-up).

Predictions written before ``trading_calendar.py`` existed had ``resolves_on`` computed
with a Mon-Fri business-day count that ignored market holidays, so on most rows it was
1-5 calendar days early (and sometimes landed on a closed day, e.g. MLK Day). This
recomputes every row's ``resolves_on`` as the trading day ``horizon_days`` sessions after
its ``as_of_date`` and updates only rows that differ.

Idempotent: a second run changes nothing. Outcomes already in ``prediction_outcomes`` stay
valid -- the resolver also required the realized label to be observable, so none was
scored early.

Run once::

    python -m volatility_mlops.monitoring.repair
"""

from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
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


def main() -> int:
    """Repair ``resolves_on`` on every prediction once."""
    logging.basicConfig(level=logging.INFO)
    n = repair_resolves_on(get_engine())
    print(f"repaired resolves_on on {n} predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
