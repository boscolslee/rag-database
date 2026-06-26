"""Query endpoints — hybrid retrieval + optional synthesis.

POST /query      — top-k hybrid search; in 'qa' mode also synthesizes an answer.
GET  /query/{id} — fetch a prior query (for the feedback loop / replay).
"""

from __future__ import annotations

import time
from uuid import UUID

from fastapi import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession

from rag.api.schemas import (
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
)
from rag.core.exceptions import ValidationError
from rag.core.security import Caller
from rag.db.models import Query
from rag.deps import CurrentCaller, DBSession
from rag.embed import get_embedder
from rag.llm import get_llm
from rag.retrieve import get_store
from rag.retrieve.reranker import Reranker
from rag.retrieve.store import SearchHit

router = APIRouter()

_VALID_MODES = ("qa", "search")


@router.post("", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> QueryResponse:
    """Run hybrid retrieval and (optionally) synthesize an answer."""
    if request.mode not in _VALID_MODES:
        raise ValidationError(f"Invalid mode {request.mode!r}; expected one of {_VALID_MODES}")

    start = time.monotonic()

    # 1. Embed the question for the dense leg.
    embedder = get_embedder()
    query_vector = await embedder.embed_one(request.question)

    # 2. Hybrid search (dense HNSW + BM25), ACL-scoped.
    store = get_store()
    hits = await store.hybrid_search(
        db, query_vector, request.question, caller, top_k=request.top_k
    )

    # 3. Optional cross-encoder rerank (no-op when RERANK_TOP_N=0).
    if request.rerank:
        hits = await Reranker().rerank(request.question, hits)

    # 4. Synthesize a cited answer in 'qa' mode (only when there's context).
    answer: str | None = None
    if request.mode == "qa" and hits:
        answer = await get_llm().synthesize(request.question, _format_context(hits))

    # 5. Persist the query (full retrieved payload for replay/feedback).
    elapsed_ms = int((time.monotonic() - start) * 1000)
    row = Query(
        user_id=caller.user_id,
        question=request.question,
        retrieved=[_hit_to_dict(h) for h in hits],
        answer=answer,
        latency_ms=elapsed_ms,
    )
    db.add(row)
    await db.commit()

    return QueryResponse(
        query_id=row.id,
        question=request.question,
        answer=answer,
        retrieved=[_hit_to_schema(h) for h in hits],
        latency_ms=elapsed_ms,
    )


@router.get("/{query_id}", response_model=QueryResponse)
async def get_query(query_id: UUID, db: AsyncSession = DBSession) -> QueryResponse:
    """Replay a prior query result (used by feedback UI + eval)."""
    row = await db.get(Query, query_id)
    if row is None:
        from rag.core.exceptions import NotFoundError

        raise NotFoundError(f"Query {query_id} not found")
    return QueryResponse(
        query_id=row.id,
        question=row.question,
        answer=row.answer,
        retrieved=[RetrievedChunk(**h) for h in row.retrieved],
        latency_ms=row.latency_ms,
    )


def _format_context(hits: list[SearchHit]) -> str:
    """Build numbered passages: '[1] <text>' — citations map back to retrieved[]."""
    return "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, start=1))


def _hit_to_dict(h: SearchHit) -> dict[str, object]:
    """Serialize a SearchHit for JSONB persistence."""
    return {
        "chunk_id": h.chunk_id,
        "document_id": h.document_id,
        "text": h.text,
        "score": h.score,
        "source_uri": h.source_uri,
        "ordinal": h.ordinal,
    }


def _hit_to_schema(h: SearchHit) -> RetrievedChunk:
    """Map a SearchHit to the API response model."""
    return RetrievedChunk(
        chunk_id=h.chunk_id,
        document_id=UUID(h.document_id),
        text=h.text,
        score=h.score,
        source_uri=h.source_uri,
        ordinal=h.ordinal,
    )
