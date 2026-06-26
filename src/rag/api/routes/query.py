"""Query endpoints — hybrid retrieval + optional synthesis.

POST /query      — top-k hybrid search; in 'qa' mode also synthesizes an answer.
GET  /query/{id} — fetch a prior query (for the feedback loop / replay).
"""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession

from rag.api.schemas import QueryRequest, QueryResponse
from rag.core.security import Caller
from rag.deps import CurrentCaller, DBSession

router = APIRouter()


@router.post("", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> QueryResponse:
    """Run hybrid retrieval and (optionally) synthesize an answer.

    TODO(phase-retrieval):
        1. Embed the question (rag.embed) for the dense leg of hybrid search.
        2. Hybrid search pgvector (dense HNSW + BM25 tsvector), ACL-filtered
           in SQL via ``acl_tags && caller.acl_tags`` (rag.retrieve.store).
        3. Optional cross-encoder rerank (rag.retrieve.reranker).
        4. If mode == 'qa': call OpenRouter via rag.llm.openrouter with the
           retrieved context to synthesize a cited answer.
        5. Persist the query (question, retrieved ids, answer, latency) for the
           feedback loop and eval.
    """
    raise NotImplementedError("Phase 2: retrieval → rerank → synthesis")


@router.get("/{query_id}", response_model=QueryResponse)
async def get_query(query_id: str, db: AsyncSession = DBSession) -> QueryResponse:
    """Replay a prior query result (used by feedback UI + eval)."""
    raise NotImplementedError("Phase 4: select query by id")
