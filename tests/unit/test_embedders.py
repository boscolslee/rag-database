"""Unit tests for the embedders (httpx mocked via respx) and RRF fusion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def _fake_settings(base: str = "https://embed.example.com/v1") -> SimpleNamespace:
    return SimpleNamespace(
        dashscope_api_key=type("S", (), {"get_secret_value": lambda self: "sk-dash"})(),
        dashscope_base_url=base,
        qwen_embedding_model="text-embedding-v3",
        jina_api_key=type("S", (), {"get_secret_value": lambda self: "sk-jina"})(),
        jina_base_url=base,
        jina_embedding_model="jina-embeddings-v3",
        embedding_dimension=4,
    )


def test_post_embeddings_parses_and_orders(monkeypatch) -> None:
    import respx

    from rag.embed import _http

    body = {
        "data": [
            {"embedding": [0.0, 0.1, 0.2, 0.3], "index": 1},
            {"embedding": [0.4, 0.5, 0.6, 0.7], "index": 0},
        ]
    }
    import asyncio

    with respx.mock(base_url="https://embed.example.com/v1") as mock:
        mock.post("/embeddings").respond(json=body)
        vecs = asyncio.run(
            _http.post_embeddings(
                base_url="https://embed.example.com/v1",
                headers={"Authorization": "Bearer k"},
                model="m",
                texts=["a", "b"],
                dimension=4,
            )
        )
    # Response is re-sorted by index → matches input order.
    assert vecs == [[0.4, 0.5, 0.6, 0.7], [0.0, 0.1, 0.2, 0.3]]


def test_post_embeddings_empty_input_returns_empty() -> None:
    import asyncio

    from rag.embed import _http

    assert (
        asyncio.run(
            _http.post_embeddings(base_url="x", headers={}, model="m", texts=[], dimension=4)
        )
        == []
    )


def test_post_embeddings_raises_on_non_200() -> None:
    import asyncio

    import respx

    from rag.core.exceptions import EmbeddingError
    from rag.embed import _http

    with respx.mock(base_url="https://embed.example.com/v1") as mock:
        mock.post("/embeddings").respond(status_code=401, text="nope")
        with pytest.raises(EmbeddingError):
            asyncio.run(
                _http.post_embeddings(
                    base_url="https://embed.example.com/v1",
                    headers={},
                    model="m",
                    texts=["a"],
                    dimension=4,
                )
            )


def test_post_embeddings_raises_on_count_mismatch() -> None:
    import asyncio

    import respx

    from rag.core.exceptions import EmbeddingError
    from rag.embed import _http

    with respx.mock(base_url="https://embed.example.com/v1") as mock:
        mock.post("/embeddings").respond(json={"data": [{"embedding": [1, 2, 3, 4], "index": 0}]})
        with pytest.raises(EmbeddingError):
            asyncio.run(
                _http.post_embeddings(
                    base_url="https://embed.example.com/v1",
                    headers={},
                    model="m",
                    texts=["a", "b"],
                    dimension=4,
                )
            )


def test_qwen_embedder_missing_key_raises(monkeypatch) -> None:
    import rag.embed.qwen as qwen_mod

    fake = _fake_settings()
    fake.dashscope_api_key = type("S", (), {"get_secret_value": lambda self: ""})()
    monkeypatch.setattr(qwen_mod, "settings", fake)
    from rag.core.exceptions import EmbeddingError

    with pytest.raises(EmbeddingError):
        qwen_mod.QwenEmbedder()


def test_qwen_embedder_calls_endpoint(monkeypatch) -> None:
    import asyncio

    import respx

    import rag.embed.qwen as qwen_mod

    monkeypatch.setattr(qwen_mod, "settings", _fake_settings())
    with respx.mock(base_url="https://embed.example.com/v1") as mock:
        mock.post("/embeddings").respond(
            json={"data": [{"embedding": [1.0, 2.0, 3.0, 4.0], "index": 0}]}
        )
        vecs = asyncio.run(qwen_mod.QwenEmbedder().embed(["hello"]))
    assert vecs == [[1.0, 2.0, 3.0, 4.0]]


def test_rrf_fuses_dense_and_sparse() -> None:
    from rag.retrieve.store import _rrf

    # A chunk appearing at rank 1 in BOTH lists should outrank one appearing once.
    shared = SimpleNamespace(id="shared", document_id="d1", text="t", ordinal=0, source_uri="u")
    only_dense = SimpleNamespace(id="od", document_id="d2", text="t2", ordinal=1, source_uri="u2")
    only_sparse = SimpleNamespace(id="os", document_id="d3", text="t3", ordinal=2, source_uri="u3")
    dense = [shared, only_dense]
    sparse = [shared, only_sparse]
    hits = _rrf(dense, sparse, top_k=3)
    assert hits[0].chunk_id == "shared"  # appears in both → highest RRF
    assert {h.chunk_id for h in hits} == {"shared", "od", "os"}


def test_rrf_empty_inputs() -> None:
    from rag.retrieve.store import _rrf

    assert _rrf([], [], top_k=5) == []


def _pg_compile(clause) -> str:
    from sqlalchemy.dialects import postgresql

    return str(clause.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


def test_acl_clause_admin_is_unrestricted() -> None:
    from rag.core.security import Caller
    from rag.retrieve.store import _acl_clause

    clause = _acl_clause(Caller(user_id="admin", acl_tags=("all",)))
    assert _pg_compile(clause).lower() == "true"


def test_acl_clause_no_tags_denies_all() -> None:
    from rag.core.security import Caller
    from rag.retrieve.store import _acl_clause

    clause = _acl_clause(Caller(user_id="nobody", acl_tags=()))
    assert _pg_compile(clause).lower() == "false"


def test_acl_clause_overlap() -> None:
    from rag.core.security import Caller
    from rag.retrieve.store import _acl_clause

    clause = _acl_clause(Caller(user_id="u", acl_tags=("hr", "it")))
    compiled = _pg_compile(clause)
    assert "&&" in compiled
    assert "hr" in compiled
    assert "it" in compiled
