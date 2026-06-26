"""Injectable retrieval + answer backends for the eval runner.

The runner is orchestration only — it asks a ``Retriever`` for chunks and an
``Answerer`` for a synthesized answer, then computes metrics. Keeping these
behind protocols means:

- unit tests inject trivial fakes (no DB, no LLM);
- ``make eval`` uses :class:`FixtureRetriever` — a deterministic in-memory
  retriever that reuses the store's real ``_rrf`` fusion, so the CI recall gate
  runs with **no Postgres and no embedding API keys**;
- ``make eval --live`` uses :class:`PgRetriever` (real pgvector + embedder);
- ``make eval-judge`` uses :class:`LlmAnswerer` (real OpenRouter synthesis).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag.config import settings
from rag.core.logging import get_logger
from rag.core.security import Caller, dev_caller
from rag.db.session import get_session_factory
from rag.embed import get_embedder
from rag.embed.base import Embedder
from rag.eval.metrics import _tokenize
from rag.llm import get_llm
from rag.retrieve import get_store
from rag.retrieve.store import PgVectorStore, SearchHit, _rrf

log = get_logger("rag.eval.backends")


class Retriever(Protocol):
    """Anything that can turn a question into a ranked list of chunks."""

    async def retrieve(self, question: str, top_k: int) -> list[SearchHit]: ...


class Answerer(Protocol):
    """Anything that can synthesize an answer from retrieved chunks."""

    async def answer(self, question: str, hits: list[SearchHit]) -> str | None: ...


def format_context(hits: list[SearchHit]) -> str:
    """Numbered passages '[1] <text>' — citations map back to ``retrieved[]``.

    Mirrors :func:`rag.api.routes.query._format_context` so the eval answerer
    feeds the synthesis model the exact same prompt shape as the live API.
    """
    return "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, start=1))


class FixtureRetriever:
    """Deterministic in-memory retriever over a bundled text corpus.

    No database, no embedding API. Both retrieval legs are scored from token
    overlap with the question (sparse = multiset overlap count, dense = set
    Jaccard) and fused with the *real* :func:`rag.retrieve.store._rrf` — so the
    recall gate exercises the same reciprocal-rank-fusion logic the live store
    uses, just over a fixed toy corpus. Tie-breaks by ``chunk_id`` for
    reproducibility.
    """

    def __init__(self, corpus_path: str | Path | None = None) -> None:
        path = Path(corpus_path or settings.eval_fixture_corpus_path)
        self._chunks: list[dict[str, object]] = []
        if path.exists():
            for raw in path.read_text(encoding="utf-8").splitlines():
                stripped = raw.strip()
                if stripped:
                    self._chunks.append(json.loads(stripped))
        log.info("fixture.load", path=str(path), n_chunks=len(self._chunks))

    async def retrieve(self, question: str, top_k: int) -> list[SearchHit]:
        q_tokens = _tokenize(question)
        q_set = set(q_tokens)
        q_counts: dict[str, int] = {}
        for t in q_tokens:
            q_counts[t] = q_counts.get(t, 0) + 1

        scored: list[tuple[float, float, dict[str, object]]] = []
        for chunk in self._chunks:
            text = str(chunk.get("text", ""))
            c_tokens = _tokenize(text)
            c_set = set(c_tokens)
            # Sparse leg: multiset overlap count (BM25-ish).
            overlap = 0
            for t in c_set:
                overlap += min(q_counts.get(t, 0), c_tokens.count(t))
            sparse_score = overlap
            # Dense leg: set Jaccard (cosine-ish stand-in).
            union = len(q_set | c_set)
            dense_score = len(q_set & c_set) / union if union else 0.0
            scored.append((dense_score, sparse_score, chunk))

        # Order each leg independently (desc, tie-break by chunk_id for stability).
        by_dense = sorted(scored, key=lambda s: (-s[0], str(s[2].get("chunk_id"))))[:top_k]
        by_sparse = sorted(scored, key=lambda s: (-s[1], str(s[2].get("chunk_id"))))[:top_k]

        dense_rows = [_to_row(c) for _, _, c in by_dense]
        sparse_rows = [_to_row(c) for _, _, c in by_sparse]
        return _rrf(dense_rows, sparse_rows, top_k)


def _to_row(chunk: dict[str, object]) -> SimpleNamespace:
    """Adapt a corpus dict to the row shape :func:`_rrf` reads."""
    return SimpleNamespace(
        id=chunk.get("chunk_id"),
        document_id=chunk.get("document_id"),
        text=chunk.get("text", ""),
        ordinal=chunk.get("ordinal", 0),
        source_uri=chunk.get("source_uri", ""),
    )


class PgRetriever:
    """Live retriever: embed the question and run the real pgvector hybrid search.

    Used only by ``--live``. Needs a running Postgres+pgvector and a configured
    embedding provider key.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        store: PgVectorStore | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        caller: Caller | None = None,
    ) -> None:
        self._embedder = embedder or get_embedder()
        self._store = store or get_store()
        self._session_factory = session_factory or get_session_factory()
        self._caller = caller or dev_caller()

    async def retrieve(self, question: str, top_k: int) -> list[SearchHit]:
        query_vector = await self._embedder.embed_one(question)
        async with self._session_factory() as db:
            return await self._store.hybrid_search(
                db, query_vector, question, self._caller, top_k=top_k
            )


class NoneAnswerer:
    """Produces no answer — golden mode (retrieval metrics only, no LLM)."""

    async def answer(self, question: str, hits: list[SearchHit]) -> str | None:
        _ = question, hits
        return None


class LlmAnswerer:
    """Synthesizes a cited answer via OpenRouter (judge mode)."""

    def __init__(self) -> None:
        self._llm = get_llm()

    async def answer(self, question: str, hits: list[SearchHit]) -> str | None:
        if not hits:
            return None
        return await self._llm.synthesize(question, format_context(hits))


__all__ = [
    "Answerer",
    "FixtureRetriever",
    "LlmAnswerer",
    "NoneAnswerer",
    "PgRetriever",
    "Retriever",
    "format_context",
]
