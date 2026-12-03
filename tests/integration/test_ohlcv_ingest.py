"""Integration tests for OHLCV ingestion against the real Postgres stack.

Marked ``integration`` (deselect with ``-m 'not integration'``). Uses a fake,
fixture-backed provider so no test ever touches a live data vendor.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.ingestion.base import OHLCV_COLUMNS, MarketDataProvider
from volatility_mlops.ingestion.ohlcv import ingest_ohlcv
from volatility_mlops.ingestion.universe import TickerSpec, upsert_tickers
from volatility_mlops.trading_calendar import add_trading_days, trading_days

pytestmark = pytest.mark.integration

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sample_ohlcv.csv"
FIXTURE_TICKERS = ["FAKEA", "FAKEB"]


class FixtureProvider(MarketDataProvider):
    """Returns the CSV fixture, ignoring the date range (deterministic)."""

    name = "fixture"

    def fetch_ohlcv(self, tickers, start, end):  # noqa: ANN001, ANN201, ARG002
        frame = pd.read_csv(FIXTURE)
        return frame[frame["ticker"].isin(tickers)]


@pytest.fixture
def engine():
    return get_engine()


@pytest.fixture(autouse=True)
def _clean_fixture_rows(engine):
    """Ensure the fixture tickers exist and start with no price rows.

    Cleans up on teardown too, so the shared dev database is never left with
    fake tickers that would pollute later quality checks.
    """
    upsert_tickers(
        engine,
        [TickerSpec(t, f"Fake {t}", "Test") for t in FIXTURE_TICKERS],
    )
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM raw_ohlcv WHERE ticker = ANY(:tickers)"),
            {"tickers": FIXTURE_TICKERS},
        )
    yield
    with engine.begin() as conn:
        # raw_ohlcv first: it references dim_ticker.
        conn.execute(
            text("DELETE FROM raw_ohlcv WHERE ticker = ANY(:tickers)"),
            {"tickers": FIXTURE_TICKERS},
        )
        conn.execute(
            text("DELETE FROM dim_ticker WHERE ticker = ANY(:tickers)"),
            {"tickers": FIXTURE_TICKERS},
        )
        # Keep the audit log free of test runs: only real ingestions remain.
        conn.execute(
            text("DELETE FROM ingestion_runs WHERE source = :source"),
            {"source": FixtureProvider.name},
        )


def _count_rows(engine) -> int:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT count(*) FROM raw_ohlcv WHERE ticker = ANY(:tickers)"),
            {"tickers": FIXTURE_TICKERS},
        ).scalar_one()


def test_ingest_writes_rows_and_records_run(engine):
    result = ingest_ohlcv(
        engine, FixtureProvider(), FIXTURE_TICKERS, date(2024, 1, 1), date(2024, 2, 1)
    )

    assert result.status == "success"
    assert result.rows_written == 6
    assert _count_rows(engine) == 6

    with engine.connect() as conn:
        run = conn.execute(
            text("SELECT source, status, rows_written FROM ingestion_runs WHERE run_id = :id"),
            {"id": result.run_id},
        ).one()
    assert run.source == "fixture"
    assert run.status == "success"
    assert run.rows_written == 6


def test_ingest_is_idempotent(engine):
    provider = FixtureProvider()
    ingest_ohlcv(engine, provider, FIXTURE_TICKERS, date(2024, 1, 1), date(2024, 2, 1))
    first = _count_rows(engine)
    ingest_ohlcv(engine, provider, FIXTURE_TICKERS, date(2024, 1, 1), date(2024, 2, 1))
    second = _count_rows(engine)

    assert first == second == 6  # re-running leaves raw_ohlcv unchanged


# --- re-adjusted history (dividends/splits) ---------------------------------------------

HISTORY_START = date(2023, 1, 3)
SPLIT_DAY = date(2024, 2, 15)  # FAKEA splits 2-for-1 at the open of this session
PRE_SPLIT = add_trading_days(SPLIT_DAY, -1)


class SplittingProvider(MarketDataProvider):
    """Synthetic daily bars for FAKEA/FAKEB as a vendor serves them on some download day.

    The vendor's history runs from ``serve_from`` to ``last``. FAKEA trades at half its
    pre-split level from ``SPLIT_DAY``. With ``adjusted`` the vendor has re-adjusted the
    past (pre-split prices halved too, so the series is continuous, as yfinance does);
    without it the past is still on the old scale (a download before the split, or a
    vendor applying it late). FAKEB never splits. ``name`` matches the cleanup fixture.
    """

    name = "fixture"

    def __init__(self, last: date, adjusted: bool = False, serve_from: date = HISTORY_START):
        self.last, self.adjusted, self.serve_from = last, adjusted, serve_from
        self.requests: list[tuple[tuple[str, ...], date, date]] = []

    def fetch_ohlcv(self, tickers, start, end):  # noqa: ANN001, ANN201
        self.requests.append((tuple(sorted(tickers)), start, end))
        rows = []
        for i, d in enumerate(trading_days(HISTORY_START, self.last)):
            if not max(start, self.serve_from) <= d <= end:
                continue
            for ticker in tickers:
                price = 100.0 * float(np.exp(0.002 * i))  # smooth, no real jumps
                if ticker == "FAKEA" and (d >= SPLIT_DAY or self.adjusted):
                    price /= 2.0
                rows.append((ticker, d, price, price * 1.01, price * 0.99, price, price, 1000))
        return pd.DataFrame(rows, columns=OHLCV_COLUMNS)

    def full_refetches(self) -> list[tuple[str, ...]]:
        return [t for t, start, _ in self.requests if start == HISTORY_START]


def _stored(engine) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(
            text(
                "SELECT ticker, trade_date, adj_close FROM raw_ohlcv "
                "WHERE ticker = ANY(:tickers) ORDER BY ticker, trade_date"
            ),
            conn,
            params={"tickers": FIXTURE_TICKERS},
        )


def _worst_stored_return(engine) -> float:
    df = _stored(engine)
    prices = df["adj_close"].astype(float)
    return float(np.log(prices / prices.groupby(df["ticker"]).shift()).abs().max())


def _load_before_split(engine, last=PRE_SPLIT):
    ingest_ohlcv(engine, SplittingProvider(last), FIXTURE_TICKERS, HISTORY_START, last)


def _incremental(engine, provider, end, history_start=HISTORY_START):
    start = add_trading_days(end, -5)
    return ingest_ohlcv(engine, provider, FIXTURE_TICKERS, start, end, history_start=history_start)


SMOOTH = 0.01  # the synthetic series moves 0.2% a day; a seam is log(2) = 0.69


def test_without_the_check_a_split_leaves_a_fake_crash(engine):
    # The bug, reproduced: upserting only the window puts re-adjusted rows next to old ones.
    _load_before_split(engine)
    after = SplittingProvider(add_trading_days(SPLIT_DAY, 2), adjusted=True)
    _incremental(engine, after, after.last, history_start=None)
    assert _worst_stored_return(engine) > 0.5


def test_a_readjusted_ticker_is_refetched_and_its_history_stays_continuous(engine):
    _load_before_split(engine)
    after = SplittingProvider(add_trading_days(SPLIT_DAY, 2), adjusted=True)
    _incremental(engine, after, after.last)
    assert after.full_refetches() == [("FAKEA",)]  # FAKEB matched and was left alone
    assert _worst_stored_return(engine) < SMOOTH


def test_a_run_for_a_past_date_rewrites_the_newer_stored_rows_too(engine):
    # Stored through PRE_SPLIT; then a --date run for a day BEFORE that. The re-fetch must
    # run through the last stored day, or the rows after the run's date keep the old scale.
    _load_before_split(engine)
    after = SplittingProvider(add_trading_days(SPLIT_DAY, 2), adjusted=True)
    _incremental(engine, after, add_trading_days(PRE_SPLIT, -10))
    assert after.requests[-1] == (("FAKEA",), HISTORY_START, PRE_SPLIT)
    assert _worst_stored_return(engine) < SMOOTH


def test_an_incomplete_refetch_fails_the_run_and_writes_nothing(engine):
    _load_before_split(engine)
    before = _stored(engine)
    # The vendor now serves FAKEA's history only from mid-2023: writing that would leave
    # the older stored rows on the old scale forever (the next overlap would match).
    partial = SplittingProvider(
        add_trading_days(SPLIT_DAY, 2), adjusted=True, serve_from=date(2023, 7, 3)
    )
    with pytest.raises(ValueError, match="incomplete"):
        _incremental(engine, partial, partial.last)
    pd.testing.assert_frame_equal(_stored(engine), before)
    with engine.connect() as conn:
        status = conn.execute(
            text(
                "SELECT status FROM ingestion_runs WHERE source = 'fixture' "
                "ORDER BY run_id DESC LIMIT 1"
            )
        ).scalar_one()
    assert status == "failed"


def test_an_adjustment_the_vendor_applies_late_is_still_caught(engine):
    # The vendor served the post-split bars for weeks WITHOUT re-adjusting the past, then
    # fixed it. By then every day of the 5-session window is after the split and matches;
    # only the anchor days a year back show the rescale.
    late_end = add_trading_days(SPLIT_DAY, 30)
    ingest_ohlcv(engine, SplittingProvider(late_end), FIXTURE_TICKERS, HISTORY_START, late_end)
    fixed = SplittingProvider(late_end, adjusted=True)
    _incremental(engine, fixed, late_end)
    assert fixed.full_refetches() == [("FAKEA",)]
    assert _worst_stored_return(engine) < SMOOTH


def test_an_incremental_run_without_changes_fetches_only_the_window(engine):
    provider = SplittingProvider(add_trading_days(SPLIT_DAY, 2), adjusted=True)
    ingest_ohlcv(engine, provider, FIXTURE_TICKERS, HISTORY_START, provider.last)
    with engine.connect() as conn:
        before = conn.execute(
            text("SELECT count(*), max(ingested_at) FROM raw_ohlcv WHERE ticker = ANY(:t)"),
            {"t": FIXTURE_TICKERS},
        ).one()
    _incremental(engine, provider, provider.last)
    assert provider.full_refetches() == [("FAKEA", "FAKEB")]  # only the initial load
    with engine.connect() as conn:
        after = conn.execute(
            text("SELECT count(*), max(ingested_at) FROM raw_ohlcv WHERE ticker = ANY(:t)"),
            {"t": FIXTURE_TICKERS},
        ).one()
    assert after == before  # no row rewritten
