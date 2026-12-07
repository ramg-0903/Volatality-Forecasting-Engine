"""Integration tests for the serving API (build-plan section 8.6 done-when).

Marked ``integration``: needs Postgres (features + universe) and the MLflow registry
(a Production model). Uses the real app factory and Flask's test client. Skips
cleanly if the preconditions (a Production model, a ticker with features) are absent,
so the suite is still meaningful on a freshly seeded environment.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from volatility_mlops.api.app import create_app
from volatility_mlops.db.engine import get_engine
from volatility_mlops.models.registry import get_production_info

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture(scope="module")
def ticker_with_features(engine):
    with engine.connect() as conn:
        # A ticker on the latest feature date: /predict forecasts only from that date.
        tk = conn.execute(
            text(
                "SELECT ticker FROM features WHERE trade_date = "
                "(SELECT max(trade_date) FROM features) ORDER BY ticker LIMIT 1"
            )
        ).scalar()
    if tk is None:
        pytest.skip("no feature rows available; run `make features` first")
    return tk


@pytest.fixture(scope="module")
def client(engine):
    if not get_production_info():
        pytest.skip("no Production model registered; run `make register` first")
    app = create_app(engine=engine)
    return app.test_client()


def test_health_reports_live_model_version(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["loaded"] is True
    assert body["model_stage"] == "Production"
    assert body["model_version"]  # non-empty version string
    assert resp.headers.get("X-Request-ID")  # request-id middleware ran


def test_predict_returns_vol_with_model_stamp(client, ticker_with_features):
    resp = client.post("/predict", json={"tickers": [ticker_with_features]})
    assert resp.status_code == 200
    body = resp.get_json()
    pred = body["predictions"][0]
    assert pred["ticker"] == ticker_with_features
    assert isinstance(pred["predicted_vol"], float) and pred["predicted_vol"] > 0
    assert pred["model_version"] == body["model"]["model_version"]


def test_predict_is_case_insensitive(client, ticker_with_features):
    resp = client.post("/predict", json={"tickers": [ticker_with_features.lower()]})
    assert resp.status_code == 200
    assert resp.get_json()["predictions"][0]["ticker"] == ticker_with_features


def test_predict_unknown_ticker_is_400(client):
    resp = client.post("/predict", json={"tickers": ["NOTATICKER"]})
    assert resp.status_code == 400
    body = resp.get_json()
    assert "NOTATICKER" in body["details"]["unknown_tickers"]


def test_predict_empty_tickers_is_400(client):
    resp = client.post("/predict", json={"tickers": []})
    assert resp.status_code == 400
    assert "tickers" in resp.get_json()["error"]


def test_predict_bad_date_is_400(client, ticker_with_features):
    resp = client.post(
        "/predict", json={"tickers": [ticker_with_features], "as_of_date": "2024/01/01"}
    )
    assert resp.status_code == 400


def test_predict_weekend_resolves_to_the_session_before(client, ticker_with_features, engine):
    """A Saturday as-of forecasts from Friday's row (the latest date on or before it)."""
    with engine.connect() as conn:
        friday = conn.execute(
            text(
                "SELECT max(trade_date) FROM features WHERE ticker = :t "
                "AND extract(isodow FROM trade_date) = 5"
            ),
            {"t": ticker_with_features},
        ).scalar()
    saturday = friday.fromordinal(friday.toordinal() + 1)
    resp = client.post(
        "/predict", json={"tickers": [ticker_with_features], "as_of_date": saturday.isoformat()}
    )
    assert resp.status_code == 200
    assert resp.get_json()["predictions"][0]["as_of_date"] == friday.isoformat()


@pytest.fixture(scope="module")
def gap(engine):
    """A (ticker, date) where the ticker has no feature row but others do (e.g. a dropped
    zero-return day), and the ticker does have an older row."""
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT t.ticker, d.trade_date
                FROM (SELECT DISTINCT trade_date FROM features) d
                CROSS JOIN (SELECT ticker, min(trade_date) AS first FROM features
                            GROUP BY ticker) t
                WHERE d.trade_date > t.first
                  AND NOT EXISTS (SELECT 1 FROM features f
                                  WHERE f.ticker = t.ticker AND f.trade_date = d.trade_date)
                ORDER BY d.trade_date DESC, t.ticker
                LIMIT 1
                """
            )
        ).first()
    if row is None:
        pytest.skip("no ticker is missing a feature row on any date")
    return row.ticker, row.trade_date


def test_predict_never_falls_back_to_an_older_row(client, gap):
    """Same rule as the daily batch: a missing row on the feature date is a 422."""
    ticker, day = gap
    resp = client.post("/predict", json={"tickers": [ticker], "as_of_date": day.isoformat()})
    assert resp.status_code == 422
    details = resp.get_json()["details"]
    assert details["missing_tickers"] == [ticker]
    assert details["feature_date"] == day.isoformat()


def test_history_returns_ordered_series(client, ticker_with_features):
    resp = client.get(f"/history?ticker={ticker_with_features}")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["ticker"] == ticker_with_features
    dates = [r["as_of_date"] for r in body["history"]]
    assert dates == sorted(dates)  # oldest first
    # Every record says whether it is a live forecast or an in-sample backfill.
    assert all(r["source"] in {"live", "backfill"} for r in body["history"])
    assert all(r["model_name"] for r in body["history"])


def test_history_limit_keeps_the_most_recent_rows(client, ticker_with_features):
    full = client.get(f"/history?ticker={ticker_with_features}").get_json()["history"]
    if not full:
        pytest.skip("no predictions for this ticker")
    latest = client.get(f"/history?ticker={ticker_with_features}&limit=1").get_json()["history"]
    assert [r["as_of_date"] for r in latest] == [max(r["as_of_date"] for r in full)]


def test_history_requires_ticker(client):
    resp = client.get("/history")
    assert resp.status_code == 400


def test_unknown_route_is_json_404(client):
    resp = client.get("/does-not-exist")
    assert resp.status_code == 404
    assert resp.is_json
    assert "error" in resp.get_json()
