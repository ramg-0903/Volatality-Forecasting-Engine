"""Unit tests for re-adjustment detection in incremental ingestion (pure, no I/O).

After a dividend or split the provider rescales a ticker's whole adjusted history, so the
rows fetched for an overlap window no longer match the stored ones. ``tickers_to_refetch``
must flag exactly those tickers (plus the ones it cannot verify), and nothing else.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from volatility_mlops.ingestion.ohlcv import (
    READJUST_TOLERANCE,
    missing_from_refetch,
    tickers_to_refetch,
)

DAYS = [date(2026, 9, 2), date(2026, 9, 3), date(2026, 9, 4)]


def _rows(ticker: str, prices: list[float], days: list[date] = DAYS) -> pd.DataFrame:
    return pd.DataFrame({"ticker": ticker, "trade_date": days, "adj_close": prices})


STORED = pd.concat([_rows("AAA", [100.0, 101.0, 102.0]), _rows("BBB", [50.0, 50.5, 51.0])])


def test_matching_overlap_needs_no_refetch():
    assert tickers_to_refetch(STORED.copy(), STORED) == []


def test_rounding_noise_is_not_a_readjustment():
    fetched = STORED.assign(adj_close=STORED["adj_close"] * (1 + READJUST_TOLERANCE / 10))
    assert tickers_to_refetch(fetched, STORED) == []


def test_a_dividend_readjustment_is_detected():
    # XOM-like ex-dividend: every past adjusted price scaled by 0.9937.
    fetched = pd.concat([_rows("AAA", [99.37, 100.36, 101.36]), _rows("BBB", [50.0, 50.5, 51.0])])
    assert tickers_to_refetch(fetched, STORED) == ["AAA"]


def test_a_split_readjustment_is_detected():
    # 2-for-1 split: the past halves. One overlapping day is enough to see it.
    fetched = pd.concat([_rows("AAA", [50.0], DAYS[:1]), _rows("BBB", [50.0, 50.5, 51.0])])
    assert tickers_to_refetch(fetched, STORED) == ["AAA"]


def test_a_ticker_without_history_is_fetched_in_full():
    fetched = pd.concat([STORED, _rows("NEW", [10.0, 10.1, 10.2])])
    assert tickers_to_refetch(fetched, STORED) == ["NEW"]


def test_a_ticker_with_no_overlapping_day_cannot_be_verified():
    # Stored history ends before the fetched window (the job missed more days than the
    # lookback): nothing to compare, so the whole history is re-fetched.
    later = [date(2026, 9, 21), date(2026, 9, 22)]
    fetched = pd.concat([_rows("AAA", [104.0, 105.0], later), STORED[STORED["ticker"] == "BBB"]])
    assert tickers_to_refetch(fetched, STORED) == ["AAA"]


def test_a_ticker_the_provider_did_not_return_is_not_refetched():
    fetched = STORED[STORED["ticker"] == "AAA"]
    assert tickers_to_refetch(fetched, STORED) == []


def test_a_complete_refetch_misses_nothing():
    assert missing_from_refetch(STORED, STORED[["ticker", "trade_date"]]) == {}


def test_a_partial_or_empty_refetch_is_reported():
    # AAA came back without its first day (it would stay on the old scale); BBB not at all.
    full = STORED[(STORED["ticker"] == "AAA") & (STORED["trade_date"] > DAYS[0])]
    assert missing_from_refetch(full, STORED[["ticker", "trade_date"]]) == {"AAA": 1, "BBB": 3}
