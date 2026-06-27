# Production-Grade RAG System — developer task runner.
# Use `make <target>`. Windows note: run under Git Bash / WSL.

.DEFAULT_GOAL := help
.PHONY: help install dev worker test lint format typecheck check \
        eval eval-live eval-judge migrate docker-up docker-down \
        docker-build release clean

PYTHON ?= python
VENV   ?= .venv
PIP    ?= $(VENV)/Scripts/pip
PY     ?= $(VENV)/Scripts/python

# Set file-local var so the whole command runs in the venv when present.
ifeq ($(OS),Windows_NT)
	PY := $(VENV)/Scripts/python
else
	PY := $(VENV)/bin/python
endif

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Create venv and install dev dependencies
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -U pip wheel
	$(PIP) install -e ".[dev]"
	$(PY) -m pre_commit install
	@echo "✓ Installed. Copy .env.example -> .env and fill in keys."

dev:  ## Run FastAPI dev server (hot reload) + demo UI at http://localhost:8000/
	$(PY) -m uvicorn rag.main:app --reload --host 0.0.0.0 --port 8000

worker:  ## Run Celery ingestion worker
	$(PY) -m celery -A rag.workers.celery_app worker --loglevel=info --concurrency=2

beat:  ## Run Celery beat scheduler (feedback-mining cron)
	$(PY) -m celery -A rag.workers.celery_app beat --loglevel=info

migrate:  ## Apply Alembic migrations to latest
	$(PY) -m alembic -c src/rag/db/migrations/alembic.ini upgrade head

migrate-new:  ## Create a new Alembic migration: make migrate-new m="msg"
	$(PY) -m alembic -c src/rag/db/migrations/alembic.ini revision --autogenerate -m "$(m)"

test:  ## Run unit tests
	$(PY) -m pytest -m "unit" $(ARGS)

test-integration:  ## Run integration tests (needs docker-compose up)
	$(PY) -m pytest -m "integration" $(ARGS)

lint:  ## Lint with Ruff
	$(PY) -m ruff check src tests

format:  ## Auto-format with Ruff
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

typecheck:  ## Type-check with mypy
	$(PY) -m mypy src

check: lint typecheck test  ## Run lint + typecheck + unit tests (CI parity)

eval:  ## Run golden-set eval — fixture retriever, no DB/keys (CI recall gate)
	$(PY) scripts/run_eval.py --mode golden $(ARGS)

eval-live:  ## Run golden-set eval — real pgvector retriever (needs DB + key)
	$(PY) scripts/run_eval.py --mode golden --live $(ARGS)

eval-judge:  ## Run golden + LLM-as-judge eval (needs OpenRouter key)
	$(PY) scripts/run_eval.py --mode judge $(ARGS)

docker-up:  ## Start Postgres + Redis via docker-compose
	docker compose up -d

docker-down:  ## Stop Postgres + Redis
	docker compose down

clean:  ## Remove caches, build artifacts, venv
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +

docker-build:  ## Build the production Docker image
	docker build -t rag-database:0.1.0 .

release: check docker-build  ## Full release checklist — lint, typecheck, test, build
	@echo ""
	@echo "================================================"
	@echo "  All checks passed. Ready to tag v0.1.0."
	@echo "  Run: git tag v0.1.0 && git push origin v0.1.0"
	@echo "================================================"
