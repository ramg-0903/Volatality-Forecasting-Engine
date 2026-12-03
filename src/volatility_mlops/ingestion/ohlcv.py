"""OHLCV ingestion: fetch, idempotent upsert, and run auditing.

Ties a provider to the database. Every run is bracketed by an ``ingestion_runs``
row (status ``running`` -> ``success``/``failed``), and prices are written with
an ``ON CONFLICT`` upsert on the ``(ticker, trade_date)`` natural key, so
re-running any date range leaves ``raw_ohlcv`` unchanged (build-plan rule 5).

**Re-adjusted history.** An adjusted price is a view *as of the download*: after a
dividend or split the provider rescales the ticker's whole past (yfinance's ``Adj
Close`` for dividends and splits, its ``Close`` and volume for splits). An incremental
run that upserts only the last few days would then leave the older stored rows on the
old scale, and the return across the seam would be fake -- about -0.5% on an ex-dividend
day, -69% on a 2-for-1 split -- flowing into features and the 21-day labels the monitor
scores against. So an incremental run (``history_start`` given) compares the fetched
rows with the stored ones on the overlapping days, and any ticker whose stored
``adj_close`` no longer matches is re-fetched over its whole stored span: its history
then sits on one scale again. A few anchor days about a year back are compared too, so an
adjustment the vendor applies days late (after the window has passed the event) is still
seen. A ticker with no stored row on any compared day (new, or a gap longer than the
lookback) is re-fetched in full too, because nothing can be verified for it. A re-fetch
that misses any stored day fails the run instead of writing a partial, mixed-scale
history.

Run as a module::

    python -m volatility_mlops.ingestion.ohlcv --start 2024-01-01 --end 2024-03-01
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from volatility_mlops.db.engine import get_engine
from volatility_mlops.ingestion.base import MarketDataProvider, normalize_ohlcv
from volatility_mlops.ingestion.providers import YFinanceProvider
from volatility_mlops.ingestion.runlog import IngestResult, finish_run, start_run
from volatility_mlops.ingestion.universe import load_universe, seed_dim_ticker

log = logging.getLogger(__name__)

#: Relative change in a stored ``adj_close`` that means the provider re-adjusted the
#: history. A dividend moves it by ~0.1-1%, a split by 50% or more; ``numeric(14,6)``
#: rounding is below 1e-6 for any price above $1.
READJUST_TOLERANCE = 1e-5

#: Calendar days back to the anchor days also compared on an incremental run (see
#: ``ingest_ohlcv``); about a year, far beyond any delay in applying an adjustment.
ANCHOR_LOOKBACK_DAYS = 365

_UPSERT_OHLCV = text(
    """
    INSERT INTO raw_ohlcv
        (ticker, trade_date, open, high, low, close, adj_close, volume, source)
    VALUES
        (:ticker, :trade_date, :open, :high, :low, :close, :adj_close, :volume, :source)
    ON CONFLICT (ticker, trade_date) DO UPDATE SET
        open = EXCLUDED.open,
        high = EXCLUDED.high,
        low = EXCLUDED.low,
        close = EXCLUDED.close,
        adj_close = EXCLUDED.adj_close,
        volume = EXCLUDED.volume,
        source = EXCLUDED.source,
        ingested_at = now()
    -- touch the row (and its timestamp) only when a value actually changed: a re-run
    -- with identical inputs leaves the table byte-for-byte unchanged (rule 5)
    WHERE (raw_ohlcv.open, raw_ohlcv.high, raw_ohlcv.low, raw_ohlcv.close,
           raw_ohlcv.adj_close, raw_ohlcv.volume, raw_ohlcv.source)
          IS DISTINCT FROM
          (EXCLUDED.open, EXCLUDED.high, EXCLUDED.low, EXCLUDED.close,
           EXCLUDED.adj_close, EXCLUDED.volume, EXCLUDED.source)
    """
)


def _build_records(frame: pd.DataFrame, source: str) -> list[dict[str, object]]:
    """Turn a normalized frame into upsert parameter dicts (NaN -> None)."""
    clean = frame.where(frame.notna(), None)
    records: list[dict[str, object]] = []
    for row in clean.to_dict("records"):
        volume = row["volume"]
        records.append(
            {
                "ticker": row["ticker"],
                "trade_date": row["trade_date"],
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
                "adj_close": row["adj_close"],
                "volume": int(volume) if volume is not None else None,
                "source": source,
            }
        )
    return records


def upsert_ohlcv(engine: Engine, frame: pd.DataFrame, source: str) -> int:
    """Upsert normalized OHLCV rows into ``raw_ohlcv``.

    Args:
        engine: Application-database engine.
        frame: A frame already conforming to the canonical OHLCV contract.
        source: Provider name, stored on every row for provenance.

    Returns:
        The number of rows upserted.
    """
    records = _build_records(frame, source)
    if not records:
        return 0
    with engine.begin() as conn:
        conn.execute(_UPSERT_OHLCV, records)
    return len(records)


def tickers_to_refetch(fetched: pd.DataFrame, stored: pd.DataFrame) -> list[str]:
    """Fetched tickers whose rows cannot simply be upserted onto the stored history (pure).

    Args:
        fetched: Normalized rows just fetched (the window, plus the anchor days).
        stored: The stored ``ticker, trade_date, adj_close`` rows on the same days.

    Returns:
        Sorted tickers to re-fetch in full: those with no stored row on any fetched day
        (a new ticker, or a gap longer than the lookback -- nothing can be verified), and
        those whose stored ``adj_close`` differs from the fetched one by more than
        :data:`READJUST_TOLERANCE` (relative) on any common day -- the provider
        re-adjusted their history.
    """
    both = fetched[["ticker", "trade_date", "adj_close"]].merge(
        stored, on=["ticker", "trade_date"], suffixes=("", "_stored")
    )
    old = both["adj_close_stored"].astype(float)
    changed = np.abs(both["adj_close"].astype(float) / old - 1.0) > READJUST_TOLERANCE
    readjusted = set(both.loc[changed, "ticker"])
    unverifiable = set(fetched["ticker"]) - set(both["ticker"])
    return sorted(readjusted | unverifiable)


def missing_from_refetch(full: pd.DataFrame, required: pd.DataFrame) -> dict[str, int]:
    """Per re-fetched ticker, how many required days the full re-fetch did not return (pure).

    ``required`` holds ``ticker, trade_date`` pairs that must be rewritten: every stored
    day in the re-fetched range plus the window's fetched days. A day left out would stay
    on the old price scale (a permanent seam no later overlap check would see), or be
    silently dropped.
    """
    got = set(zip(full["ticker"], full["trade_date"], strict=True))
    missing: dict[str, int] = {}
    for ticker, day in zip(required["ticker"], required["trade_date"], strict=True):
        if (ticker, day) not in got:
            missing[ticker] = missing.get(ticker, 0) + 1
    return missing


def _read_stored(engine: Engine, sql: str, params: dict[str, Any]) -> pd.DataFrame:
    stored = pd.read_sql(text(sql), engine, params=params, parse_dates=["trade_date"])
    stored["trade_date"] = stored["trade_date"].dt.date
    return stored


def _refetch_full_history(
    engine: Engine,
    provider: MarketDataProvider,
    frame: pd.DataFrame,
    refetch: list[str],
    history_start: date,
    end: date,
) -> pd.DataFrame:
    """Re-fetch ``refetch`` over their whole stored span; return ``frame`` with them replaced.

    The re-fetch runs through the LATER of ``end`` and each ticker's last stored day, so
    a run for a past date (``--date``) cannot leave the newer stored rows on the old scale.

    Raises:
        ValueError: If the re-fetch misses any stored day (or any day of the window) of a
            re-fetched ticker -- writing it would leave old-scale rows behind.
    """
    stored = _read_stored(
        engine,
        "SELECT ticker, trade_date FROM raw_ohlcv "
        "WHERE ticker = ANY(:tickers) AND trade_date >= :start",
        {"tickers": refetch, "start": history_start},
    )
    through = max([end, *stored["trade_date"]])
    log.warning(
        "re-fetching %s..%s for %d ticker(s) whose stored prices no longer match the "
        "provider (re-adjusted, new, or unverifiable): %s",
        history_start,
        through,
        len(refetch),
        ", ".join(refetch),
    )
    full = normalize_ohlcv(provider.fetch_ohlcv(refetch, history_start, through))
    window = frame.loc[frame["ticker"].isin(refetch), ["ticker", "trade_date"]]
    missing = missing_from_refetch(full, pd.concat([stored, window]))
    if missing:
        detail = ", ".join(f"{t}: {n} days" for t, n in sorted(missing.items()))
        raise ValueError(
            f"full re-fetch of re-adjusted tickers is incomplete ({detail}); nothing was "
            "written, because the missing stored rows would stay on the old price scale"
        )
    return pd.concat([frame[~frame["ticker"].isin(refetch)], full])


def ingest_ohlcv(
    engine: Engine,
    provider: MarketDataProvider,
    tickers: Sequence[str],
    start: date,
    end: date,
    history_start: date | None = None,
) -> IngestResult:
    """Fetch prices for ``tickers`` over ``[start, end]`` and upsert them.

    The run is recorded in ``ingestion_runs`` regardless of outcome. Tickers must
    already exist in ``dim_ticker`` (the foreign key is enforced); the CLI seeds
    the universe first.

    Args:
        engine: Application-database engine.
        provider: Market-data source.
        tickers: Symbols to ingest.
        start: First trade date, inclusive.
        end: Last trade date, inclusive.
        history_start: For an incremental run: where a ticker's history starts. Any
            ticker the provider re-adjusted (or that cannot be verified) is then
            re-fetched over its whole stored span -- see the module docstring. Omit for
            a run that writes the whole range itself (the backfill).

    Returns:
        The run id, rows written, and terminal status.

    Raises:
        Exception: Re-raised after the run is marked ``failed`` (including an incomplete
            re-fetch, see :func:`_refetch_full_history`).
    """
    run_id = start_run(engine, provider.name, start, end)
    try:
        frame = normalize_ohlcv(provider.fetch_ohlcv(list(tickers), start, end))
        if history_start is not None and not frame.empty:
            # Compare the window AND a few anchor days ~a year back: a re-adjustment
            # rescales every day before its event, so an old day still shows one the
            # vendor applied too late for the window to see.
            anchor = start - timedelta(days=ANCHOR_LOOKBACK_DAYS)
            anchor_end = anchor + timedelta(days=6)  # at least one session
            probe = (
                normalize_ohlcv(provider.fetch_ohlcv(list(tickers), anchor, anchor_end))
                if anchor >= history_start
                else frame.iloc[:0]
            )
            stored = _read_stored(
                engine,
                "SELECT ticker, trade_date, adj_close FROM raw_ohlcv "
                "WHERE ticker = ANY(:tickers) AND (trade_date BETWEEN :start AND :end "
                "OR trade_date BETWEEN :anchor AND :anchor_end)",
                {
                    "tickers": list(tickers),
                    "start": start,
                    "end": end,
                    "anchor": anchor,
                    "anchor_end": anchor_end,
                },
            )
            refetch = tickers_to_refetch(pd.concat([frame, probe]), stored)
            if refetch:
                frame = _refetch_full_history(engine, provider, frame, refetch, history_start, end)
        rows = upsert_ohlcv(engine, frame, source=provider.name)
    except Exception as exc:  # noqa: BLE001 -- record the failure, then re-raise
        finish_run(engine, run_id, "failed", error=str(exc))
        raise
    finish_run(engine, run_id, "success", rows_written=rows)
    return IngestResult(run_id=run_id, rows_written=rows, status="success")


def main(argv: Sequence[str] | None = None) -> int:
    """Seed the universe, then ingest OHLCV for the requested date range."""
    parser = argparse.ArgumentParser(description="Ingest daily OHLCV bars.")
    parser.add_argument("--start", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument(
        "--tickers",
        nargs="*",
        help="Symbols to ingest; defaults to the whole universe.",
    )
    args = parser.parse_args(argv)

    engine = get_engine()
    universe = load_universe()
    seed_dim_ticker(engine, universe)

    tickers = args.tickers or universe.all_tickers()
    # An ad-hoc range is incremental too: re-adjusted tickers are re-fetched in full.
    result = ingest_ohlcv(
        engine,
        YFinanceProvider(),
        tickers,
        args.start,
        args.end,
        history_start=universe.history_start,
    )

    print(
        f"run {result.run_id}: {result.status}, "
        f"{result.rows_written} rows upserted for {len(tickers)} tickers "
        f"[{args.start} .. {args.end}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
