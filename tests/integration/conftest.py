"""Integration-suite isolation: the suite leaves the dev database and registry as it found them.

Integration tests run against the real dev Postgres and MLflow, because what they check
is behaviour on the real data. Two mechanisms keep that from polluting it:

1. **Restore.** The monitoring/audit tables the tests legitimately write to (the outputs
   of the code under test) are snapshotted before the first integration test and
   restored after the last one -- including when a test fails midway.
2. **Guard.** Every other table (raw prices, macro, features, ...) and the MLflow state
   (registered model versions and stages, active runs per experiment) are fingerprinted
   before and after; any difference fails the session at teardown, naming the table.
   Tests that change these (e.g. editing a feature row) must restore them themselves.

Not covered: MLflow tags and artifacts, and files under ``artifacts/``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import inspect, text

from volatility_mlops.db.engine import get_engine

# Outputs of the code under test; restored wholesale. Parents before children (FK order).
RESTORED_TABLES = (
    "alerts",
    "predictions",
    "prediction_outcomes",
    "performance_metrics",
    "drift_reports",
    "promotion_log",
)


def _fingerprint() -> dict[str, Any]:
    from mlflow.tracking import MlflowClient

    from volatility_mlops.models.tracking import configure_mlflow

    engine = get_engine()
    out: dict[str, Any] = {}
    with engine.connect() as conn:
        for table in sorted(inspect(engine).get_table_names()):
            # Table names come from the catalog, not user input. An order-independent sum
            # of row hashes: no sort, no giant string.
            out[f"table {table}"] = tuple(
                conn.execute(
                    text(
                        "SELECT count(*), coalesce(sum(hashtextextended(t::text, 0)), 0) "
                        f"FROM {table} t"
                    )
                ).one()
            )
    configure_mlflow()
    client = MlflowClient()
    for model in client.search_registered_models():
        versions = client.search_model_versions(f"name='{model.name}'")
        out[f"model {model.name}"] = sorted((v.version, v.current_stage) for v in versions)
    for exp in client.search_experiments():
        out[f"runs in {exp.name}"] = len(client.search_runs([exp.experiment_id], max_results=50000))
    return out


@pytest.fixture(scope="session", autouse=True)
def _suite_leaves_no_trace() -> Iterator[None]:
    engine = get_engine()
    before = _fingerprint()
    with engine.begin() as conn:
        for table in RESTORED_TABLES:
            conn.execute(text(f"DROP TABLE IF EXISTS _snap_{table}"))
            conn.execute(text(f"CREATE TABLE _snap_{table} AS TABLE {table}"))
    try:
        yield
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"TRUNCATE {', '.join(RESTORED_TABLES)}"))
            for table in RESTORED_TABLES:
                conn.execute(text(f"INSERT INTO {table} SELECT * FROM _snap_{table}"))
                conn.execute(text(f"DROP TABLE _snap_{table}"))

    after = _fingerprint()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    if changed:
        detail = "\n".join(f"  {k}: {before.get(k)} -> {after.get(k)}" for k in changed)
        pytest.fail(
            "integration tests left the dev database/registry changed; the test that "
            f"touched these must restore them:\n{detail}",
            pytrace=False,
        )
