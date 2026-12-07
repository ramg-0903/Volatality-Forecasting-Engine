COMPOSE := docker compose
PYTHON   := python3

.DEFAULT_GOAL := help
.PHONY: help env install lock up down logs ps restart test lint fmt typecheck migrate seed ingest ingest-macro backfill quality features data-dictionary baselines challenger register serve flow-daily flow-weekly drift backfill-predictions resolve performance alerts monitor demo-drift demo-drift-clean notebook db-shell mlflow-open clean

help:  ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------
.env:
	@cp .env.template .env
	@echo "created .env from .env.template - review it before running make up"

env: .env  ## Create .env from the template if it does not exist

install:  ## Install the package and dev tooling into the active environment
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

lock:  ## Recompile the hash-pinned lockfiles (requirements*.txt) from pyproject.toml
	$(PYTHON) -m pip install --quiet pip-tools  # lock-gen tooling; intentionally not a project dependency
	$(PYTHON) -m piptools compile --generate-hashes --output-file=requirements.txt pyproject.toml
	$(PYTHON) -m piptools compile --generate-hashes --extra=dev --output-file=requirements-dev.txt pyproject.toml

# -----------------------------------------------------------------------------
# Stack
# -----------------------------------------------------------------------------
up: .env  ## Start Postgres and MLflow, wait for both to report healthy
	$(COMPOSE) up -d --build --wait
	@echo ""
	@echo "  postgres  localhost:$$(grep -E '^POSTGRES_HOST_PORT=' .env | cut -d= -f2)"
	@echo "  mlflow    http://localhost:$$(grep -E '^MLFLOW_HOST_PORT=' .env | cut -d= -f2)"

down:  ## Stop services, keeping data volumes
	$(COMPOSE) down

logs:  ## Follow logs from all services
	$(COMPOSE) logs -f

ps:  ## Show service status
	$(COMPOSE) ps

restart: down up  ## Restart the stack

# -----------------------------------------------------------------------------
# Quality
# -----------------------------------------------------------------------------
test:  ## Run the test suite
	pytest

lint:  ## Check formatting and lint rules
	ruff format --check .
	ruff check .

fmt:  ## Apply formatting and autofixable lint rules
	ruff format .
	ruff check --fix .

typecheck:  ## Run mypy over src/
	mypy

# -----------------------------------------------------------------------------
# Database
# -----------------------------------------------------------------------------
migrate: .env  ## Apply forward-only SQL migrations to the application database (idempotent)
	$(PYTHON) -m volatility_mlops.db.migrate

seed: .env  ## Seed dim_ticker from config/universe.yml (idempotent)
	$(PYTHON) -m volatility_mlops.ingestion.universe

ingest: .env  ## Ingest OHLCV over a date range, e.g. make ingest START=2024-01-01 END=2024-03-01
	$(PYTHON) -m volatility_mlops.ingestion.ohlcv --start $(START) --end $(END)

ingest-macro: .env  ## Ingest FRED macro series (defaults to full history through today)
	$(PYTHON) -m volatility_mlops.ingestion.macro

backfill: .env  ## Full historical backfill of OHLCV + macro (chunked, idempotent, resumable)
	$(PYTHON) -m volatility_mlops.ingestion.backfill

quality: .env  ## Run the data quality gate over all data (exits non-zero on error-severity failure)
	$(PYTHON) -m volatility_mlops.quality.runner

features: .env  ## Build the features table from raw data (idempotent)
	$(PYTHON) -m volatility_mlops.features.build

data-dictionary: .env  ## Regenerate assets/feature_dictionary.md from the feature contract
	$(PYTHON) -m volatility_mlops.features.dictionary

# -----------------------------------------------------------------------------
# Modeling
# -----------------------------------------------------------------------------
baselines: .env  ## Evaluate the baseline ladder walk-forward and log to MLflow
	$(PYTHON) -m volatility_mlops.models.evaluate

challenger: .env  ## Search + evaluate the challenger vs all baselines; write the comparison
	$(PYTHON) -m volatility_mlops.models.challenger

register: .env  ## Train, register, and promote the production model to the MLflow registry
	$(PYTHON) -m volatility_mlops.models.registry

# -----------------------------------------------------------------------------
# Serving
# -----------------------------------------------------------------------------
serve: .env  ## Run the Flask serving API (health, predict, history) on API_PORT (default 8000)
	$(PYTHON) -m volatility_mlops.api.app

# -----------------------------------------------------------------------------
# Orchestration
# -----------------------------------------------------------------------------
flow-daily: .env  ## Run the daily inference flow once (ingest->quality->features->predict), e.g. make flow-daily DATE=2026-09-09
	$(PYTHON) -m volatility_mlops.flows.daily $(if $(DATE),--date $(DATE),)

flow-weekly: .env  ## Run the weekly retrain flow once (rebuild->guardrails->train->gate->promote/reject)
	$(PYTHON) -m volatility_mlops.flows.weekly $(if $(DATE),--date $(DATE),)

# -----------------------------------------------------------------------------
# Monitoring
# -----------------------------------------------------------------------------
drift: .env  ## Generate a drift report vs the frozen reference window, e.g. make drift DATE=2026-09-09
	$(PYTHON) -m volatility_mlops.monitoring.drift $(if $(DATE),--date $(DATE),)

backfill-predictions: .env  ## Demo only: forecast past labelled dates (source=backfill), e.g. make backfill-predictions DAYS=120
	$(PYTHON) -m volatility_mlops.monitoring.backfill $(if $(DAYS),--days $(DAYS),)

resolve: .env  ## Score matured predictions against realized vol -> prediction_outcomes, e.g. make resolve DATE=2026-09-09
	$(PYTHON) -m volatility_mlops.monitoring.resolve $(if $(DATE),--date $(DATE),)

performance: .env  ## Recompute the rolling 63-day error series from resolved outcomes -> performance_metrics
	$(PYTHON) -m volatility_mlops.monitoring.performance

alerts: .env  ## Evaluate the alert rules for one date -> alerts, e.g. make alerts DATE=2026-09-09
	$(PYTHON) -m volatility_mlops.monitoring.alerts $(if $(DATE),--date $(DATE),)

monitor: .env  ## Run the monitoring flow (drift -> resolve -> metrics -> alerts), e.g. make monitor DATE=2026-09-09
	$(PYTHON) -m volatility_mlops.flows.monitoring $(if $(DATE),--date $(DATE),)

demo-drift: .env  ## Inject a 3x vol shock into a throwaway DB copy and watch the alerts fire (KEEP=1, RETRAIN=1)
	$(PYTHON) -m volatility_mlops.monitoring.demo $(if $(KEEP),--keep,) $(if $(RETRAIN),--retrain,)

demo-drift-clean: .env  ## Tear down a kept (or crashed) drift demo: DB copy, demo model, its runs and HTML
	$(PYTHON) -m volatility_mlops.monitoring.demo --clean


# -----------------------------------------------------------------------------
# Notebooks
# -----------------------------------------------------------------------------
notebook: .env  ## Launch JupyterLab for the learning notebooks (needs the [notebooks] extra)
	jupyter lab --notebook-dir=notebooks

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
db-shell:  ## Open psql against the application database
	$(COMPOSE) exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

mlflow-open: .env  ## Open the MLflow UI in a browser
	@open "http://localhost:$$(grep -E '^MLFLOW_HOST_PORT=' .env | cut -d= -f2)"

clean:  ## Stop services AND DELETE ALL DATA VOLUMES
	@printf "This deletes the Postgres data and MLflow artifacts. Continue? [y/N] " \
		&& read ans && [ "$$ans" = "y" ]
	$(COMPOSE) down -v
