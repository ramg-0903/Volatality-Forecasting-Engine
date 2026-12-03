"""The trading calendar against the real data (build-plan Day 23 follow-up).

Marked ``integration``: needs Postgres. Two guarantees:

1. The calendar's trading days are exactly the dates the market actually traded in the
   data. If NYSE announces a new unscheduled closure and ``config/calendar.yml`` is not
   updated -- or the provider skips a day -- this fails and names the date.
2. Every prediction's ``resolves_on`` is a trading day, and for every prediction whose
   answer is in, it equals the date the answer actually became observable.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from volatility_mlops.db.engine import get_engine
from volatility_mlops.trading_calendar import add_trading_days, is_trading_day, trading_days

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    return get_engine()


def test_calendar_matches_the_dates_the_market_traded(engine):
    with engine.connect() as conn:
        traded = [r[0] for r in conn.execute(text("SELECT DISTINCT trade_date FROM features"))]
    if not traded:
        pytest.skip("no features built")
    expected = set(trading_days(min(traded), max(traded)))
    actual = set(traded)
    assert sorted(actual - expected) == [], "data has dates the calendar says were closed"
    assert sorted(expected - actual) == [], "calendar has trading days missing from the data"


def test_every_resolves_on_is_the_true_observable_date(engine):
    # Read-only: every stored resolves_on is 21 NYSE sessions after its as-of date and,
    # where the label exists, the date it actually became observable.
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT DISTINCT as_of_date, horizon_days, resolves_on FROM predictions")
        ).all()
        resolves = [r.resolves_on for r in rows]
        wrong = [r for r in rows if add_trading_days(r.as_of_date, r.horizon_days) != r.resolves_on]
        mismatched = conn.execute(
            text(
                """
                SELECT count(*) FROM predictions p
                JOIN features f ON f.ticker = p.ticker AND f.trade_date = p.as_of_date
                WHERE f.target_available_on IS NOT NULL
                  AND f.target_available_on <> p.resolves_on
                """
            )
        ).scalar_one()
    assert rows, "no predictions to check"
    assert wrong == []
    assert all(is_trading_day(d) for d in resolves)
    assert mismatched == 0
