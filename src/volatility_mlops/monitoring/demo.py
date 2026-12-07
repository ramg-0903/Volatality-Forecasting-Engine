"""Drift-injection demo (build-plan Day 24): watch the monitoring loop catch a vol shock.

Runs entirely in a THROWAWAY copy of the database with a COPY of the Production model, so
the real data, predictions and registry entry are never touched::

    make demo-drift                # inject, run the chain, report, tear down
    make demo-drift KEEP=1         # ... keep the demo database/model to inspect
    make demo-drift RETRAIN=1      # ... then run the operator-triggered retrain
    make demo-drift-clean          # tear down a kept demo

A failed run tears itself down (KEEP applies only to a run that finished).

What happens:

1. **Setup.** ``CREATE DATABASE volatility_demo TEMPLATE volatility`` (an exact copy), and
   the Production version is registered again under ``volatility-demo`` (same run, so the
   same artifact, frozen drift reference and calibration). The process then points
   ``DATABASE_URL`` and ``REGISTERED_MODEL_NAME`` at the copies; every library call below
   is the production code path, unmodified.
2. **Inject.** ``SESSIONS`` synthetic trading sessions after the last real one, for every
   ticker: daily log returns and high-low ranges at ``MULTIPLIER`` x the ticker's own
   recent (63-session) level, VIX at ``MULTIPLIER`` x its last close; volume drawn around
   its recent median with its recent dispersion (unshocked -- constant volume would make
   the volume z-score 0/0), rates carried flat. Seeded, so the demo is reproducible.
3. **Chain, day by day** -- exactly what the daily flow does after ingestion: quality
   gate -> features -> live forecast -> monitoring flow (drift -> resolve -> metrics ->
   alerts). Features are rebuilt once up front: a date's features use only data up to its
   close (rule 3), so they are identical to a day-by-day rebuild, and with ``SESSIONS``
   <= 21 no synthetic date has a label yet, so every forecast is genuinely live.
4. **Report** what fired and when. Then, only with ``RETRAIN=1``, the operator runs the
   weekly retrain flow; its gate decision lands in ``promotion_log``. Alerts never do this
   themselves.

Honest limits, printed with the report: the accuracy alerts cannot fire here -- a forecast
is scored 21 sessions after it is made and the rolling MAE needs 63 scored dates, so the
lagging signal is months behind the leading one (which is the point of having drift).
The forecast-drift check only flags forecasts outside the training range, so forecasts
that double but stay inside it (2020 was higher) do not trip it -- and the boosted trees
are effectively bounded by the highest vol they were trained on. The shock is synthetic
and abrupt; a real regime change usually builds up.

Inside the copy the shock is also the "future" of the last 21 REAL dates: their 21-day
labels now contain synthetic returns (the last one entirely), the real forecast of the
last real date is scored against a synthetic outcome on day 21, and a ``RETRAIN=1``
challenger trains and validates on those labels -- as it would if the shock were real.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url

from volatility_mlops.paths import ARTIFACTS_DIR
from volatility_mlops.trading_calendar import add_trading_days

DEMO_DB = "volatility_demo"
DEMO_MODEL = "volatility-demo"
SESSIONS = 21  # <= HORIZON, so no synthetic date is labelled (every forecast is live)
MULTIPLIER = 3.0
SEED = 24
LOOKBACK = 63  # sessions used to measure each ticker's "normal" level
SOURCE = "synthetic-demo"
# Where the weekly retrain logs runs (models/challenger.py, models/registry.py).
RETRAIN_EXPERIMENTS = ("volatility-challenger-search", "volatility-registry")
STATE_PATH = ARTIFACTS_DIR / "demo" / "state.json"


# --------------------------------------------------------------------------------------
# Synthetic data (pure)
# --------------------------------------------------------------------------------------
def synthetic_ohlcv(
    history: pd.DataFrame, dates: list[date], multiplier: float, seed: int
) -> pd.DataFrame:
    """Continue every ticker's prices over ``dates`` at ``multiplier`` x its recent vol.

    Args:
        history: Recent ``raw_ohlcv`` rows (``ticker, trade_date, open, high, low, close,
            adj_close, volume``), at least two sessions per ticker.
        dates: The synthetic trading days, in order, all after the history.
        multiplier: Scale on the daily log-return std and on the high-low wicks (the
            range beyond the open-to-close move), so the whole range scales by about it.
        seed: RNG seed (reproducible).

    Returns:
        One row per ticker and date in ``raw_ohlcv``'s columns, with ``source`` set. Each
        day opens at the previous close; ``close / adj_close`` keeps its last ratio.
    """
    rng = np.random.default_rng(seed)
    out = []
    for ticker, h in history.sort_values(["ticker", "trade_date"]).groupby("ticker"):
        h = h.tail(LOOKBACK + 1)
        sigma = multiplier * float(np.diff(np.log(h["adj_close"].astype(float))).std(ddof=1))
        # The day's range = its open-to-close move (already scaled via the returns) plus the
        # wicks beyond it; scale only the wicks, or the move would be counted twice.
        hl = np.log(h["high"].astype(float).to_numpy() / h["low"].astype(float).to_numpy())
        oc = np.abs(
            np.log(h["close"].astype(float).to_numpy() / h["open"].astype(float).to_numpy())
        )
        wick = multiplier * float(np.median(np.clip(hl - oc, 0.0, None)))
        last = h.iloc[-1]
        ratio = float(last["close"]) / float(last["adj_close"])
        adj, close = float(last["adj_close"]), float(last["close"])
        log_volume = np.log(h["volume"].astype(float).clip(lower=1).to_numpy())
        vol_median, vol_spread = float(np.median(log_volume)), float(log_volume.std(ddof=1))
        for d in dates:
            prev_close = close
            adj *= float(np.exp(rng.normal(0.0, sigma)))
            close = adj * ratio
            up, down = rng.uniform(0.5, 1.5, 2) * wick / 2
            out.append(
                {
                    "ticker": ticker,
                    "trade_date": d,
                    "open": prev_close,
                    "high": max(prev_close, close) * float(np.exp(up)),
                    "low": min(prev_close, close) * float(np.exp(-down)),
                    "close": close,
                    "adj_close": adj,
                    "volume": int(np.exp(rng.normal(vol_median, vol_spread))),
                    "source": SOURCE,
                }
            )
    df = pd.DataFrame(out)
    price_cols = ["open", "high", "low", "close", "adj_close"]
    df[price_cols] = df[price_cols].round(6)  # raw_ohlcv stores numeric(14, 6)
    return df


def synthetic_macro(
    last: dict[str, float], dates: list[date], vix_multiplier: float
) -> pd.DataFrame:
    """Macro rows for ``dates``: VIX at ``vix_multiplier`` x its last close, rates flat."""
    rows = [
        {
            "series_id": sid,
            "obs_date": d,
            "value": round(value * (vix_multiplier if sid == "VIXCLS" else 1.0), 6),
        }
        for sid, value in sorted(last.items())
        for d in dates
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Setup / teardown
# --------------------------------------------------------------------------------------
def _real_url() -> str:
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return url


def _admin_engine(real_url: str) -> Engine:
    """Engine on the ``postgres`` maintenance database.

    CREATE/DROP DATABASE need autocommit and must not run while connected to the template
    or the target.
    """
    url = make_url(real_url).set(database="postgres")
    return create_engine(url, isolation_level="AUTOCOMMIT")


def _demo_url(real_url: str) -> str:
    real = make_url(real_url)
    if real.database == DEMO_DB:
        raise RuntimeError("DATABASE_URL already points at the demo database")
    return real.set(database=DEMO_DB).render_as_string(hide_password=False)


def _demo_db_exists(admin: Engine) -> bool:
    with admin.connect() as conn:
        return bool(
            conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": DEMO_DB}
            ).first()
        )


def create_demo_database(real_url: str) -> None:
    """Copy the application database to ``volatility_demo`` (refuses if one exists)."""
    admin = _admin_engine(real_url)
    if _demo_db_exists(admin):
        raise RuntimeError(f"{DEMO_DB} already exists; run `make demo-drift-clean` first")
    template = make_url(real_url).database
    with admin.connect() as conn:
        try:
            conn.execute(text(f'CREATE DATABASE "{DEMO_DB}" TEMPLATE "{template}"'))
        except Exception as exc:  # noqa: BLE001 -- explain the one common cause
            raise RuntimeError(
                f"could not copy {template!r}: Postgres needs no other open connections to "
                "it while copying (close notebooks / psql sessions / a running API)"
            ) from exc


def copy_production_model() -> dict[str, Any]:
    """Register the Production version again as ``volatility-demo`` v1 in Production.

    Same run (artifact, drift reference and calibration) and the same version tags, so
    the demo model behaves exactly like the real one. Returns what teardown needs.
    """
    from mlflow.tracking import MlflowClient

    from volatility_mlops.models.registry import load_model_config
    from volatility_mlops.models.tracking import configure_mlflow

    configure_mlflow()
    client = MlflowClient()
    real_name = load_model_config().registered_model_name
    (src,) = client.get_latest_versions(real_name, stages=["Production"])
    client.create_registered_model(DEMO_MODEL)
    mv = client.create_model_version(DEMO_MODEL, src.source, run_id=src.run_id, tags=src.tags)
    client.transition_model_version_stage(DEMO_MODEL, mv.version, "Production")
    return {"source_model": f"{real_name} v{src.version}", "source_run_id": src.run_id}


def teardown(real_url: str, state: dict[str, Any]) -> list[str]:
    """Drop the demo database, the demo registry entry and the MLflow runs the demo made.

    Deletes only runs the demo recorded creating (``state["runs_created"]``) plus the
    demo model's own versions' runs, and never a run that a non-demo registered model
    version uses (the copied model's source run in particular).
    """
    from mlflow.tracking import MlflowClient

    from volatility_mlops.models.tracking import configure_mlflow

    done = []
    admin = _admin_engine(real_url)
    if _demo_db_exists(admin):
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE "{DEMO_DB}" WITH (FORCE)'))
        done.append(f"dropped database {DEMO_DB}")

    configure_mlflow()
    client = MlflowClient()
    protected = {
        v.run_id
        for m in client.search_registered_models()
        if m.name != DEMO_MODEL
        for v in client.search_model_versions(f"name='{m.name}'")
    }
    demo_runs = set()
    if client.search_registered_models(filter_string=f"name='{DEMO_MODEL}'"):
        demo_runs = {v.run_id for v in client.search_model_versions(f"name='{DEMO_MODEL}'")}
        client.delete_registered_model(DEMO_MODEL)
        done.append(f"deleted registered model {DEMO_MODEL}")
    # Runs the demo's retrain logged (challenger search + registration), recorded by id.
    demo_runs |= set(state.get("runs_created", []))
    for run_id in sorted(demo_runs - protected):
        client.delete_run(run_id)
    if demo_runs - protected:
        done.append(f"deleted {len(demo_runs - protected)} MLflow run(s) the demo created")

    for name in state.get("html_created", []):
        Path(name).unlink(missing_ok=True)
    STATE_PATH.unlink(missing_ok=True)
    return done


# --------------------------------------------------------------------------------------
# The chain
# --------------------------------------------------------------------------------------
_UPSERT_OHLCV = text(
    """
    INSERT INTO raw_ohlcv (ticker, trade_date, open, high, low, close, adj_close, volume, source)
    VALUES (:ticker, :trade_date, :open, :high, :low, :close, :adj_close, :volume, :source)
    ON CONFLICT (ticker, trade_date) DO UPDATE SET
        open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
        close = EXCLUDED.close, adj_close = EXCLUDED.adj_close, volume = EXCLUDED.volume,
        source = EXCLUDED.source
    """
)
_UPSERT_MACRO = text(
    """
    INSERT INTO raw_macro (series_id, obs_date, value) VALUES (:series_id, :obs_date, :value)
    ON CONFLICT (series_id, obs_date) DO UPDATE SET value = EXCLUDED.value
    """
)


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in r.items()} for r in df.to_dict("records")]


def inject_shock(engine: Engine) -> list[date]:
    """Append the synthetic sessions to the (demo) database; returns their dates."""
    history = pd.read_sql(
        text(
            "SELECT ticker, trade_date, open, high, low, close, adj_close, volume FROM ("
            "  SELECT *, row_number() OVER (PARTITION BY ticker ORDER BY trade_date DESC) AS k"
            "  FROM raw_ohlcv) t WHERE k <= :n"
        ),
        engine,
        params={"n": LOOKBACK + 1},
    )
    history["trade_date"] = pd.to_datetime(history["trade_date"]).dt.date
    last_day = max(history["trade_date"])
    dates = [add_trading_days(last_day, i) for i in range(1, SESSIONS + 1)]
    with engine.connect() as conn:
        last_macro: dict[str, float] = dict(
            conn.execute(
                text(
                    "SELECT DISTINCT ON (series_id) series_id, value::float FROM raw_macro "
                    "WHERE value IS NOT NULL ORDER BY series_id, obs_date DESC"
                )
            ).all()
        )
    prices = synthetic_ohlcv(history, dates, MULTIPLIER, SEED)
    macro = synthetic_macro(last_macro, dates, MULTIPLIER)
    with engine.begin() as conn:
        conn.execute(_UPSERT_OHLCV, _records(prices))
        conn.execute(_UPSERT_MACRO, _records(macro))
    return dates


@dataclass
class DayResult:
    """What the chain did on one synthetic day."""

    day: date
    quality_failed: list[str]
    forecasts: int
    drift_verdict: str
    drifting_share: float | None
    mean_forecast: float | None
    realized_21: float | None
    alerts: list[tuple[str, str, str]]


def run_chain(engine: Engine, dates: list[date]) -> list[DayResult]:
    """Quality -> features (once) -> per day: live forecast + monitoring flow."""
    from volatility_mlops.features.build import build_features
    from volatility_mlops.flows.daily import write_predictions
    from volatility_mlops.flows.monitoring import daily_monitoring
    from volatility_mlops.models.registry import get_production_info, load_production_model
    from volatility_mlops.quality.runner import run_quality_checks

    failed: dict[date, list[str]] = {}
    for d in dates:  # the gate halts the chain on an error-severity failure, as in prod
        results = run_quality_checks(engine, start=d, end=d, run_date=d, raise_on_error=True)
        failed[d] = [r.check_name for r in results if not r.passed]
    build_features(engine)

    info = get_production_info()
    model = load_production_model()
    out = []
    for d in dates:
        n = write_predictions(engine, model, info, d)
        summary = daily_monitoring(d)
        with engine.connect() as conn:
            stats = conn.execute(
                text("SELECT drift_stats FROM drift_reports WHERE report_date = :d"), {"d": d}
            ).scalar_one()
            realized = conn.execute(
                text("SELECT avg(exp(log_rv_21)) FROM features WHERE trade_date = :d"), {"d": d}
            ).scalar_one()
            mean_fc = conn.execute(
                text(
                    "SELECT avg(predicted_vol) FROM predictions WHERE as_of_date = :d "
                    "AND source = 'live' AND model_name = :m"
                ),
                {"d": d, "m": info["name"]},
            ).scalar_one()
        out.append(
            DayResult(
                d,
                failed[d],
                n,
                summary["drift_verdict"],
                stats.get("share_drifting"),
                None if mean_fc is None else float(mean_fc),
                None if realized is None else float(realized),
                summary["alerts"],
            )
        )
    return out


def last_real_day(engine: Engine, before: date) -> tuple[float, float] | None:
    """Mean forecast and mean realized 21-day vol on the last real date (the yardstick)."""
    from volatility_mlops.features.contract import load_feature_contract
    from volatility_mlops.models.registry import load_production_model

    cols = load_feature_contract().feature_names()
    df = pd.read_sql(
        text(
            f"SELECT {', '.join(cols)} FROM features WHERE trade_date = "
            "(SELECT max(trade_date) FROM features WHERE trade_date < :d)"
        ),
        engine,
        params={"d": before},
    )
    if df.empty:
        return None
    forecast = np.asarray(load_production_model().predict(df), dtype=float)
    return float(forecast.mean()), float(np.exp(df["log_rv_21"]).mean())


def print_report(days: list[DayResult], base: tuple[float, float] | None) -> None:
    """The day-by-day chain report (vol figures are annualized, universe means)."""
    print(
        f"\nInjected {len(days)} sessions at {MULTIPLIER:g}x vol, {days[0].day} .. {days[-1].day}"
    )
    if base is not None:
        print(f"Last real day: mean forecast {base[0]:.3f}, realized 21-day vol {base[1]:.3f}")
    print(
        f"\n{'day':>3} {'date':10} {'quality':10} {'drift':8} {'drifting':>8} "
        f"{'rv21':>6} {'fc':>6}  alerts"
    )
    first: dict[str, date] = {}
    for i, r in enumerate(days, 1):
        alerts = ", ".join(f"{sev}:{sig}" for sev, sig, _ in r.alerts) or "-"
        for sev, sig, _ in r.alerts:
            first.setdefault(f"{sig} {sev}", r.day)
        share = "-" if r.drifting_share is None else f"{r.drifting_share:.0%}"
        fc = "-" if r.mean_forecast is None else f"{r.mean_forecast:.3f}"
        rv = "-" if r.realized_21 is None else f"{r.realized_21:.3f}"
        quality = ",".join(r.quality_failed) or "ok"
        print(
            f"{i:>3} {r.day} {quality:10} {r.drift_verdict:8} {share:>8} {rv:>6} {fc:>6}  {alerts}"
        )
    print("\nFirst fired:")
    for key, d in sorted(first.items(), key=lambda kv: kv[1]):
        print(f"  {key:24s} {d} (day {[r.day for r in days].index(d) + 1})")
    if not first:
        print("  nothing")
    print(
        "\ndrifting = share of monitored columns beyond their warning threshold; rv21 = mean\n"
        "trailing 21-day realized vol; fc = mean live 21-day-ahead forecast.\n"
        "\nNot shown, by design: accuracy alerts. A forecast is scored 21 sessions after it\n"
        "is made and the rolling MAE needs 63 scored dates, so the error signal lags drift\n"
        "by months. Drift is the early warning; error is the confirmation.\n"
        "The forecast-drift check only flags forecasts outside the training range: forecasts\n"
        "can rise a lot and stay inside it, and boosted trees are effectively bounded by the\n"
        "highest vol they were trained on. Alerts never retrain; the operator decides\n"
        "(make demo-drift RETRAIN=1)."
    )


def _retrain_run_ids() -> set[str]:
    """Active run ids in the experiments the weekly retrain logs to."""
    from mlflow.tracking import MlflowClient

    from volatility_mlops.models.tracking import configure_mlflow

    configure_mlflow()
    client = MlflowClient()
    ids: set[str] = set()
    for name in RETRAIN_EXPERIMENTS:
        exp = client.get_experiment_by_name(name)
        if exp is not None:
            ids |= {
                r.info.run_id for r in client.search_runs([exp.experiment_id], max_results=50000)
            }
    return ids


def operator_retrain(engine: Engine, state: dict[str, Any]) -> None:
    """The explicit operator step: run the weekly retrain flow and show its decision.

    The runs it logs are recorded in ``state`` (even if it fails) so teardown removes
    exactly those. Something else logging to the same experiments during the retrain
    would be recorded too -- don't run a real retrain at the same time.
    """
    from volatility_mlops.flows.weekly import weekly_retrain

    print("\nOPERATOR: alerts reviewed -> triggering the weekly retrain flow on the demo data")
    before = _retrain_run_ids()
    try:
        summary = weekly_retrain()
    finally:
        state["runs_created"] = sorted(_retrain_run_ids() - before)
        STATE_PATH.write_text(json.dumps(state))
    print(f"  decision: {summary['decision']} (challenger v{summary['challenger_version']})")
    print(f"  reason:   {summary['reason']}")
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT decision, reason, created_at FROM promotion_log ORDER BY id DESC LIMIT 1")
        ).one()
    print(f"  promotion_log: {row.decision} at {row.created_at:%Y-%m-%d %H:%M}")


def main(argv: list[str] | None = None) -> int:
    """Run (or clean up) the drift-injection demo."""
    parser = argparse.ArgumentParser(description="Drift-injection demo in a throwaway DB.")
    parser.add_argument("--keep", action="store_true", help="keep the demo DB and model")
    parser.add_argument("--retrain", action="store_true", help="run the operator retrain")
    parser.add_argument("--clean", action="store_true", help="only tear down a kept demo")
    args = parser.parse_args(argv)

    real_url = _real_url()
    state: dict[str, Any] = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    if args.clean:
        for line in teardown(real_url, state) or ["nothing to clean"]:
            print(line)
        return 0
    if state or _demo_db_exists(_admin_engine(real_url)):
        raise SystemExit("a previous demo was kept or crashed; run `make demo-drift-clean`")

    from volatility_mlops.models.registry import MODEL_NAME_ENV
    from volatility_mlops.monitoring.drift import ARTIFACT_DIR

    state = {"html_created": [], "runs_created": []}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state))  # written first: a crash can still be cleaned
    kept = False
    try:
        create_demo_database(real_url)
        state |= copy_production_model()
        STATE_PATH.write_text(json.dumps(state))
        # From here on, every library call reads and writes only the copies.
        os.environ["DATABASE_URL"] = _demo_url(real_url)
        os.environ[MODEL_NAME_ENV] = DEMO_MODEL
        from volatility_mlops.db.engine import get_engine

        engine = get_engine()
        before_html = set(ARTIFACT_DIR.glob("*.html"))
        dates = inject_shock(engine)
        clash = [d for d in dates if (ARTIFACT_DIR / f"drift_{d.isoformat()}.html").exists()]
        if clash:  # the demo would overwrite a real report it must not touch
            raise RuntimeError(f"real drift HTML exists for demo date(s) {clash}; move it first")
        print(
            f"demo: copied the database to {DEMO_DB} and {state['source_model']} to "
            f"{DEMO_MODEL}; injected {len(dates)} sessions"
        )
        try:
            days = run_chain(engine, dates)
        finally:
            state["html_created"] = [str(p) for p in set(ARTIFACT_DIR.glob("*.html")) - before_html]
            STATE_PATH.write_text(json.dumps(state))
        print_report(days, last_real_day(engine, dates[0]))
        if args.retrain:
            operator_retrain(engine, state)
        kept = args.keep
    finally:
        os.environ["DATABASE_URL"] = real_url
        os.environ.pop(MODEL_NAME_ENV, None)
        if kept:
            print(
                f"\nkept: database {DEMO_DB}, model {DEMO_MODEL}, drift HTML in "
                f"{ARTIFACT_DIR}. Remove with `make demo-drift-clean`."
            )
        else:
            for line in teardown(real_url, state):
                print(f"cleanup: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
