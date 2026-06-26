"""Unit tests for the zero-infra demo UI endpoints (no DB, no keys)."""

from __future__ import annotations

import httpx
import pytest

from rag.config import settings
from rag.main import create_app

pytestmark = pytest.mark.unit


@pytest.fixture()
def _app(monkeypatch, tmp_path):
    # Isolate eval report writes to a tmp dir so tests don't litter the repo.
    monkeypatch.setattr(settings, "eval_report_dir", str(tmp_path))
    return create_app()


async def test_demo_query_returns_ranked_chunks(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post(
            "/demo/query",
            json={"question": "What is the remote work policy?", "mode": "qa", "top_k": 5},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["synthesized"] is False  # no OPENROUTER_API_KEY in tests
    assert data["answer"] is None
    assert len(data["retrieved"]) > 0
    assert data["retrieved"][0]["chunk_id"] == "c-remote-01"  # right chunk ranked #1
    assert "remote" in data["retrieved"][0]["text"].lower()
    assert data["latency_ms"] >= 0


async def test_demo_eval_run_passes_gate(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/demo/eval/run")
    assert resp.status_code == 200
    data = resp.json()
    assert data["n_items"] > 0
    assert data["recall_at_k"] >= settings.eval_recall_threshold
    assert data["passed"] is True
    assert data["report_path"]
    assert len(data["items"]) == data["n_items"]


async def test_demo_eval_latest_after_run(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        await client.post("/demo/eval/run")
        resp = await client.get("/demo/eval/latest")
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is True
    assert data["recall_at_k"] is not None
    assert data["n_items"] > 0


async def test_demo_eval_latest_when_none(monkeypatch, tmp_path) -> None:
    app = create_app()
    monkeypatch.setattr(settings, "eval_report_dir", str(tmp_path))  # empty dir
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.get("/demo/eval/latest")
    assert resp.status_code == 200
    data = resp.json()
    assert data["available"] is False
    assert data["n_items"] is None


async def test_root_serves_ui(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert "<html" in resp.text.lower()
    assert "RAG System" in resp.text
