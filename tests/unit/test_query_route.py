"""Unit tests for POST /query with mocked embedder/store/LLM (no DB)."""

from __future__ import annotations

from uuid import UUID, uuid4

import httpx
import pytest

from rag.core.security import Caller
from rag.deps import caller as caller_dep
from rag.deps import get_db
from rag.main import create_app
from rag.retrieve.store import SearchHit

pytestmark = pytest.mark.unit


class _FakeSession:
    """Captures add/commit; assigns ids so the route can read row.id."""

    def __init__(self) -> None:
        self.added: list[object] = []

    def add(self, obj: object) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = uuid4()  # type: ignore[attr-defined]
        self.added.append(obj)

    async def commit(self) -> None:
        pass


class _FakeEmbedder:
    async def embed_one(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed_one(t) for t in texts]


def _fake_hits() -> list[SearchHit]:
    return [
        SearchHit(
            chunk_id="c1",
            document_id=str(uuid4()),
            text="Employees receive 20 days of paid leave per year.",
            score=0.91,
            source_uri="hr.md",
            ordinal=0,
        )
    ]


class _FakeStore:
    async def hybrid_search(self, db, query_vector, query_text, caller, top_k=None):
        return _fake_hits()


class _FakeLLM:
    async def synthesize(self, question: str, context: str, *, model: str | None = None) -> str:
        return "20 days of paid leave [1]"


class _FakeReranker:
    enabled = False

    async def rerank(self, query: str, hits, top_n: int | None = None):
        return hits


@pytest.fixture()
def _app(monkeypatch):
    app = create_app()

    async def _fake_db() -> _FakeSession:
        yield _FakeSession()

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[caller_dep] = lambda: Caller(user_id="alice", acl_tags=("hr",))

    import rag.api.routes.query as q

    monkeypatch.setattr(q, "get_embedder", lambda: _FakeEmbedder())
    monkeypatch.setattr(q, "get_store", lambda: _FakeStore())
    monkeypatch.setattr(q, "get_llm", lambda: _FakeLLM())
    monkeypatch.setattr(q, "Reranker", _FakeReranker)
    return app


async def test_query_qa_mode_synthesizes_answer(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/query", json={"question": "how much leave?", "mode": "qa"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == "20 days of paid leave [1]"
    assert len(data["retrieved"]) == 1
    assert "20 days" in data["retrieved"][0]["text"]
    assert data["latency_ms"] >= 0
    UUID(data["query_id"])  # valid uuid


async def test_query_search_mode_returns_no_answer(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/query", json={"question": "leave?", "mode": "search"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] is None
    assert len(data["retrieved"]) == 1


async def test_query_rejects_invalid_mode(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/query", json={"question": "x", "mode": "bogus"})
    assert resp.status_code == 422
