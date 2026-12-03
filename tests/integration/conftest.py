"""Integration-suite guard: the suite must leave the dev database and registry unchanged.

Integration tests run against the real dev Postgres and MLflow, because what they check
is behaviour on the real data. The price is that a test which writes and forgets to
clean up silently pollutes the data every later run (and the deploy) is built on. Each
test is responsible for restoring what it touches; this session-scoped guard enforces it.

Before the first integration test it fingerprints every table (row count plus an md5 of
all rows, timestamps included) and the MLflow state (registered model versions and
stages, active runs per experiment). After the last one it fingerprints again and
reports every difference as an error at teardown, naming the table, so a leaking test is
caught the run it is introduced.

It only arms when integration tests were collected, and steps aside (with a warning) if
the database is unreachable -- those tests skip or fail on their own in that case.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import inspect, text

_Fingerprint = dict[str, Any]


def _fingerprint() -> _Fingerprint:
    from mlflow.tracking import MlflowClient

    from volatility_mlops.db.engine import get_engine
    from volatility_mlops.models.tracking import configure_mlflow

    engine = get_engine()
    out: _Fingerprint = {}
    with engine.connect() as conn:
        for table in sorted(inspect(engine).get_table_names()):
            # Table names come from the catalog, not user input.
            out[f"table {table}"] = conn.execute(
                text(
                    "SELECT count(*), "
                    "md5(coalesce(string_agg(t::text, '|' ORDER BY t::text), '')) "
                    f"FROM {table} t"
                )
            ).one()
    configure_mlflow()
    client = MlflowClient()
    for model in client.search_registered_models():
        versions = client.search_model_versions(f"name='{model.name}'")
        out[f"model {model.name}"] = sorted((v.version, v.current_stage) for v in versions)
    for exp in client.search_experiments():
        out[f"runs in {exp.name}"] = len(client.search_runs([exp.experiment_id], max_results=50000))
    return out


@pytest.fixture(scope="session", autouse=True)
def _suite_leaves_no_trace(request: pytest.FixtureRequest) -> Iterator[None]:
    integration = any(item.get_closest_marker("integration") for item in request.session.items)
    if not integration:
        yield
        return
    try:
        before = _fingerprint()
    except Exception as exc:  # noqa: BLE001 -- no DB/MLflow: the tests report it themselves
        warnings.warn(
            f"isolation guard disabled: cannot fingerprint dev state ({exc})", stacklevel=1
        )
        yield
        return

    yield

    after = _fingerprint()
    changed = sorted(
        key for key in before.keys() | after.keys() if before.get(key) != after.get(key)
    )
    if changed:
        detail = "\n".join(f"  {k}: {before.get(k)} -> {after.get(k)}" for k in changed)
        pytest.fail(
            "integration tests left the dev database/registry changed; the test that "
            f"touched these must restore them:\n{detail}",
            pytrace=False,
        )
