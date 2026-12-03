"""Unit tests for the NYSE trading calendar (pure; no database, no network).

Each holiday rule is checked against NYSE's published schedule, including the awkward
cases: weekend shifts, the New Year's Saturday exception, Juneteenth's 2022 start, Good
Friday, and an unscheduled closure from ``config/calendar.yml``.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest
import yaml

from volatility_mlops.trading_calendar import (
    CALENDAR_CONFIG_PATH,
    _NYSEHolidayRules,
    add_trading_days,
    closures,
    is_trading_day,
    trading_days,
)


def test_2025_closures_match_nyse_published_schedule():
    assert closures(date(2025, 1, 1), date(2025, 12, 31)) == [
        date(2025, 1, 1),  # New Year's Day
        date(2025, 1, 9),  # National day of mourning, President Carter (unscheduled)
        date(2025, 1, 20),  # MLK Day
        date(2025, 2, 17),  # Presidents Day
        date(2025, 4, 18),  # Good Friday
        date(2025, 5, 26),  # Memorial Day
        date(2025, 6, 19),  # Juneteenth
        date(2025, 7, 4),  # Independence Day
        date(2025, 9, 1),  # Labor Day
        date(2025, 11, 27),  # Thanksgiving
        date(2025, 12, 25),  # Christmas
    ]


@pytest.mark.parametrize(
    ("day", "open_"),
    [
        (date(2021, 12, 24), False),  # Christmas on Saturday -> closed the Friday before
        (date(2021, 12, 31), True),  # New Year's on Saturday is NOT moved to Friday
        (date(2023, 1, 2), False),  # New Year's on Sunday -> closed the Monday after
        (date(2021, 6, 18), True),  # Juneteenth only from 2022
        (date(2022, 6, 20), False),  # Juneteenth 2022 on Sunday -> Monday
        (date(2027, 6, 18), False),  # Juneteenth 2027 on Saturday -> Friday
        (date(2026, 7, 3), False),  # Independence Day 2026 on Saturday -> Friday
        (date(2024, 3, 29), False),  # Good Friday
        (date(2025, 11, 28), True),  # day after Thanksgiving: early close, still open
        (date(2012, 10, 29), False),  # Hurricane Sandy (unscheduled)
        (date(2025, 11, 29), False),  # Saturday
    ],
)
def test_specific_days(day, open_):
    assert is_trading_day(day) is open_


def test_add_trading_days_skips_closures():
    # 21 sessions after 2025-11-19 skips Thanksgiving: one day later than Mon-Fri counting.
    assert add_trading_days(date(2025, 11, 19), 21) == date(2025, 12, 19)
    # Christmas, New Year's, the Carter closure and MLK Day all fall in this window.
    # (Mon-Fri counting gave 2025-01-20 -- MLK Day, when the market was closed.)
    assert add_trading_days(date(2024, 12, 20), 21) == date(2025, 1, 24)


def test_negative_offsets_walk_backwards_over_closures():
    assert add_trading_days(date(2025, 12, 1), -1) == date(2025, 11, 28)
    assert add_trading_days(date(2025, 11, 28), -1) == date(2025, 11, 26)  # skips Thanksgiving


def test_zero_offset_rolls_a_closed_day_forward():
    assert add_trading_days(date(2025, 11, 29), 0) == date(2025, 12, 1)  # Saturday -> Monday
    assert add_trading_days(date(2025, 12, 1), 0) == date(2025, 12, 1)  # already open


def test_offset_from_a_closed_day_lands_on_the_next_session():
    assert add_trading_days(date(2025, 11, 29), 1) == date(2025, 12, 1)


def test_offsets_always_land_on_trading_days_and_round_trip():
    for d in trading_days(date(2024, 1, 1), date(2025, 12, 31)):
        later = add_trading_days(d, 21)
        assert is_trading_day(later)
        assert len(trading_days(d + timedelta(days=1), later)) == 21  # exactly 21 sessions
        assert add_trading_days(later, -21) == d


def test_dates_before_the_verified_range_are_refused():
    with pytest.raises(ValueError, match="verified range"):
        is_trading_day(date(2001, 9, 11))


def test_an_offset_that_walks_out_of_range_is_refused():
    # The input is in range but the result is not: the count of sessions before
    # valid_from (2010-01-01) cannot be trusted, so it must not be returned.
    with pytest.raises(ValueError, match="verified range"):
        add_trading_days(date(2010, 1, 6), -10)
    with pytest.raises(ValueError, match="rules end"):
        add_trading_days(date(2100, 12, 28), 21)


def test_a_range_ending_past_the_rules_is_refused():
    with pytest.raises(ValueError, match="rules end"):
        trading_days(date(2100, 12, 1), date(2101, 1, 31))
    with pytest.raises(ValueError, match="rules end"):
        closures(date(2100, 12, 1), date(2101, 1, 31))


def test_adhoc_closures_are_well_formed():
    entries = yaml.safe_load(CALENDAR_CONFIG_PATH.read_text())["adhoc_closures"]
    regular = set(_NYSEHolidayRules().holidays("2010-01-01", "2100-12-31").date)
    for entry in entries:
        day = pd.Timestamp(entry["date"]).date()
        assert entry.get("reason"), f"{day} needs a reason"
        assert day.weekday() < 5, f"{day} is a weekend; it is closed anyway"
        assert day not in regular, f"{day} is already a regular holiday"
