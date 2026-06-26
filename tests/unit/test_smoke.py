"""Smoke tests for Phase 0 wiring.

These confirm the app boots and routes are registered — no DB/Redis needed.
Ingestion/query/feedback tests land with their respective phases; the
get_db/get_session plumbing is covered by integration tests (needs Postgres).
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_settings_load() -> None:
    """The typed settings singleton loads with sensible local defaults."""
    from rag.config import settings

    assert settings.app_name == "rag-database"
    # Judge model must differ from the synthesis model (no self-grading).
    assert settings.eval_judge_model != settings.openrouter_chat_model
    assert settings.openrouter_chat_model == "openai/gpt-4o-mini"


def test_app_factory_builds() -> None:
    """create_app() returns a FastAPI app with all route prefixes mounted."""
    from rag.main import create_app

    app = create_app()
    paths = {r.path for r in app.routes}
    assert "/health" in paths
    assert "/health/ready" in paths
    assert "/documents" in paths
    assert "/query" in paths
    assert "/feedback" in paths
    assert "/feedback/mine" in paths
