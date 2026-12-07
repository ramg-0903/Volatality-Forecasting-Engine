"""The NYSE trading calendar: which dates are trading days, and day arithmetic over them.

A date is a **trading day** when it is a weekday, is not a regular NYSE holiday, and is
not an unscheduled closure. Regular holidays are *rules* (computed for any year by pandas'
holiday machinery); unscheduled closures -- storms, national days of mourning -- are
*data*, listed with a reason in ``config/calendar.yml``.

Regular-holiday rules (NYSE):

- New Year's Day, Jan 1 -- Sunday moves to Monday, but a Saturday is NOT moved to the
  Friday before (Dec 31 is the last trading day of the year; 2021-12-31 was open).
- Independence Day (Jul 4), Christmas (Dec 25), Juneteenth (Jun 19, from 2022) -- a
  Saturday closes the Friday before, a Sunday closes the Monday after.
- MLK (3rd Mon Jan), Presidents (3rd Mon Feb), Memorial (last Mon May), Labor (1st Mon
  Sep), Thanksgiving (4th Thu Nov).
- Good Friday -- two days before Easter Sunday.

The calendar is verified against the real trading dates in the data (16 years, 0
disagreements apart from the listed closures). Early-close days are full trading days.

All offsets count **trading days, not calendar days**.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay

from volatility_mlops.paths import CONFIG_DIR

CALENDAR_CONFIG_PATH = CONFIG_DIR / "calendar.yml"

# Regular holidays are generated up to this date; past it every weekday would look open.
_RULES_END = date(2100, 12, 31)


class _NYSEHolidayRules(AbstractHolidayCalendar):
    """NYSE's regular (rule-based) holidays. Unscheduled closures are added separately."""

    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def _load_config(path: Path = CALENDAR_CONFIG_PATH) -> tuple[date, list[date]]:
    """Return ``(valid_from, adhoc_closure_dates)`` from ``calendar.yml``."""
    data = yaml.safe_load(path.read_text())
    valid_from = pd.Timestamp(data["valid_from"]).date()
    closures = [pd.Timestamp(entry["date"]).date() for entry in data.get("adhoc_closures", [])]
    return valid_from, closures


@lru_cache(maxsize=1)
def _calendar() -> tuple[date, pd.DatetimeIndex, CustomBusinessDay]:
    """Build (once) the valid-from date, the full closure set, and the session offset."""
    valid_from, adhoc = _load_config()
    regular = _NYSEHolidayRules().holidays(start=pd.Timestamp(valid_from), end=_RULES_END)
    closures = regular.union(pd.DatetimeIndex(pd.to_datetime(adhoc))).sort_values()
    return valid_from, closures, CustomBusinessDay(holidays=list(closures))


def _check_range(d: date) -> pd.Timestamp:
    """Refuse a date outside ``[valid_from, _RULES_END]``, where the answer would be wrong.

    Before ``valid_from`` the closure list is not verified; after ``_RULES_END`` no
    holidays are generated, so every weekday would silently count as a trading day.
    """
    valid_from, _, _ = _calendar()
    if not valid_from <= d <= _RULES_END:
        raise ValueError(f"{d} is outside the calendar's range [{valid_from}, {_RULES_END}]")
    return pd.Timestamp(d)


def closures(start: date, end: date) -> list[date]:
    """Weekday closures (regular holidays + unscheduled) in ``[start, end]``."""
    _check_range(start)
    _check_range(end)
    _, all_closures, _ = _calendar()
    window = all_closures[
        (all_closures >= pd.Timestamp(start)) & (all_closures <= pd.Timestamp(end))
    ]
    return [ts.date() for ts in window if ts.weekday() < 5]


def is_trading_day(d: date) -> bool:
    """True when NYSE is open on ``d`` (a weekday that is not a holiday or closure)."""
    ts = _check_range(d)
    _, all_closures, _ = _calendar()
    return ts.weekday() < 5 and ts not in all_closures


def trading_days(start: date, end: date) -> list[date]:
    """All trading days in ``[start, end]`` (inclusive), in order."""
    _check_range(start)
    _check_range(end)
    _, _, session = _calendar()
    return [ts.date() for ts in pd.date_range(start, end, freq=session)]


def add_trading_days(d: date, n: int) -> date:
    """The date ``n`` trading days after ``d`` (before it, if ``n`` is negative).

    ``add_trading_days(t, 21)`` is the 21st trading session after ``t`` -- the close at
    which a 21-day-ahead forecast made at the close of ``t`` can be scored. If ``d`` is
    not itself a trading day, the first step lands on the nearest session in the
    direction of travel; ``n == 0`` rolls a non-trading ``d`` forward to the next session.

    Raises:
        ValueError: If ``d`` or the result is outside ``[valid_from, 2100-12-31]`` (e.g. a
            long negative offset), where the count could be wrong.
    """
    ts = _check_range(d)
    _, _, session = _calendar()
    result = session.rollforward(ts).date() if n == 0 else (ts + n * session).date()
    _check_range(result)
    return result
