"""pgvector-backed vector store — hybrid dense + BM25 search.

Embeddings and chunk text live together in Postgres. ``Chunk.embedding`` is a
``Vector`` column with an HNSW index (dense ANN); ``Chunk.tsv`` is a generated
``tsvector`` with a GIN index (BM25). Hybrid search fuses both signals via
pgvector's :func:`ts_rank` + cosine distance, all in one SQL statement.

Access control is enforced *inside* the search query as a SQL array overlap
(``Document.acl_tags && caller_tags``) rather than via an external metadata
filter — see ADR 0003 and :mod:`rag.retrieve.filters`.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.config import settings
from rag.core.security import Caller


@dataclass(frozen=True)
class SearchHit:
    """A single retrieved chunk with provenance."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    source_uri: str
    ordinal: int


class PgVectorStore:
    """Hybrid (dense + BM25) search over the ``chunks`` table.

    The store is a thin SQL facade; sessions are passed per-call so it stays
    stateless and testable. The actual fusion strategy (RRF vs. weighted
    ts_rank+cosine) is finalized in Phase 2.
    """

    def __init__(self) -> None:
        self._top_k = settings.retrieval_top_k

    async def upsert(self, chunks: list[dict[str, object]]) -> None:
        """Upsert a batch of chunk rows (id, document_id, ordinal, text, hash, embedding).

        TODO(phase-ingestion): bulk ``insert().on_conflict_do_update`` keyed on
        ``hash`` for idempotent re-ingest, returning the affected chunk ids.
        """
        raise NotImplementedError("Phase 1: pgvector bulk upsert")

    async def hybrid_search(
        self,
        db: object,
        query_vector: list[float],
        query_text: str,
        caller: Caller,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Run a hybrid (dense HNSW + BM25 tsvector) search scoped to the caller's ACL.

        TODO(phase-retrieval):
            1. Resolve caller tags via rag.retrieve.filters.acl_overlap_sql.
            2. Dense leg: ``embedding <=> :query_vector`` (cosine distance).
            3. Sparse leg: ``tsv @@ plainto_tsquery(:query_text)`` + ts_rank.
            4. Fuse (e.g. reciprocal rank fusion) and slice to top_k.
            5. Map rows → SearchHit.
        """
        raise NotImplementedError("Phase 2: hybrid search")

    async def delete_by_document(self, db: object, document_id: str) -> None:
        """Delete all chunks (and thus vectors) for a document — cascade handles the rest."""
        raise NotImplementedError("Phase 1: delete chunks by document_id")
