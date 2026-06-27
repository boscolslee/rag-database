"""Unit tests for GET /health and GET /health/ready endpoints."""

from __future__ import annotations

import httpx
import pytest

from rag.main import create_app

pytestmark = pytest.mark.unit


@pytest.fixture()
def _app() -> object:
    return create_app()


async def test_health_returns_ok(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["app"] == "rag-database"


async def test_ready_returns_degraded_when_deps_unreachable(monkeypatch) -> None:
    """When DB and Redis are unreachable, /health/ready returns degraded (still 200)."""
    from rag.api.routes import health as health_mod

    async def _fail_db() -> tuple[str, bool]:
        return "error: ConnectionError", False

    async def _fail_redis() -> tuple[str, bool]:
        return "error: ConnectionRefusedError", False

    async def _fail_celery() -> tuple[str, bool]:
        return "error: CeleryNotRunning", False

    monkeypatch.setattr(health_mod, "_check_database", _fail_db)
    monkeypatch.setattr(health_mod, "_check_redis", _fail_redis)
    monkeypatch.setattr(health_mod, "_check_celery", _fail_celery)

    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.get("/health/ready")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert "error" in data["checks"]["database"]
    assert "error" in data["checks"]["redis"]
    assert "error" in data["checks"]["celery"]