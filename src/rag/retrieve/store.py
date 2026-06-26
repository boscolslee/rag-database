"""pgvector-backed vector store — hybrid dense + BM25 search.

Embeddings and chunk text live together in Postgres. ``Chunk.embedding`` is a
``Vector`` column with an HNSW index (dense ANN); ``Chunk.tsv`` is a generated
``tsvector`` with a GIN index (BM25). Hybrid search runs the dense and sparse
legs separately (each scoped by the caller's ACL) and fuses them with
reciprocal rank fusion (RRF).

Access control is enforced *inside* each leg as a SQL array overlap
(``Document.acl_tags && caller_tags``) — see ADR 0003.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from sqlalchemy import delete, false, func, select, true
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from rag.config import settings
from rag.core.security import Caller
from rag.db.models import Chunk as ChunkModel
from rag.db.models import Document

# RRF constant; standard value from the original TREC paper.
RRF_K = 60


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

    Stateless: sessions are passed per-call so a single store instance is safe
    to share across requests and the ingestion worker.
    """

    def __init__(self) -> None:
        self._top_k = settings.retrieval_top_k

    async def upsert(self, db: AsyncSession, chunks: list[ChunkModel]) -> None:
        """Bulk upsert chunk rows, keyed on ``(document_id, ordinal)``.

        Re-ingesting the same document updates text/hash/embedding in place;
        the ``tsv`` column regenerates automatically from ``text``.
        """
        if not chunks:
            return
        records = [
            {
                "id": c.id,
                "document_id": c.document_id,
                "ordinal": c.ordinal,
                "text": c.text,
                "token_count": c.token_count,
                "hash": c.hash,
                "embedding": c.embedding,
            }
            for c in chunks
        ]
        stmt = pg_insert(ChunkModel).values(records)
        stmt = stmt.on_conflict_do_update(
            index_elements=["document_id", "ordinal"],
            set_={
                "text": stmt.excluded.text,
                "token_count": stmt.excluded.token_count,
                "hash": stmt.excluded.hash,
                "embedding": stmt.excluded.embedding,
            },
        )
        await db.execute(stmt)

    async def hybrid_search(
        self,
        db: AsyncSession,
        query_vector: list[float],
        query_text: str,
        caller: Caller,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Run a hybrid (dense HNSW + BM25 tsvector) search scoped to the caller's ACL.

        Each leg returns up to ``top_k`` results; the two lists are fused with
        reciprocal rank fusion (``1 / (RRF_K + rank)`` summed per chunk).
        """
        limit = top_k or self._top_k
        acl = _acl_clause(caller)

        # Dense leg: cosine distance via the HNSW index.
        dist = ChunkModel.embedding.cosine_distance(query_vector)
        dense_q = (
            select(
                ChunkModel.id,
                ChunkModel.document_id,
                ChunkModel.text,
                ChunkModel.ordinal,
                Document.source_uri,
            )
            .select_from(ChunkModel)
            .join(Document, Document.id == ChunkModel.document_id)
            .where(ChunkModel.embedding.isnot(None))
            .where(acl)
            .order_by(dist)
            .limit(limit)
        )

        # Sparse leg: BM25 over the generated tsvector.
        tsq = func.plainto_tsquery("english", query_text)
        sparse_q = (
            select(
                ChunkModel.id,
                ChunkModel.document_id,
                ChunkModel.text,
                ChunkModel.ordinal,
                Document.source_uri,
                func.ts_rank(ChunkModel.tsv, tsq).label("rank"),
            )
            .select_from(ChunkModel)
            .join(Document, Document.id == ChunkModel.document_id)
            .where(ChunkModel.tsv.op("@@")(tsq))
            .where(acl)
            .order_by(func.ts_rank(ChunkModel.tsv, tsq).desc())
            .limit(limit)
        )

        dense_rows = (await db.execute(dense_q)).all()
        sparse_rows = (await db.execute(sparse_q)).all()
        return _rrf(dense_rows, sparse_rows, limit)

    async def delete_by_document(self, db: AsyncSession, document_id: str) -> None:
        """Delete all chunks (and thus vectors) for a document."""
        await db.execute(delete(ChunkModel).where(ChunkModel.document_id == UUID(document_id)))


def _acl_clause(caller: Caller) -> ColumnElement[bool]:
    """Build the row-level access-control expression on ``Document.acl_tags``.

    admin → ``TRUE`` (no restriction); no tags → ``FALSE`` (deny all); otherwise
    the array overlap ``Document.acl_tags && caller_tags``.
    """
    if caller.is_admin:
        return true()
    tags = list(caller.acl_tags)
    if not tags:
        return false()
    return cast(ColumnElement[bool], Document.acl_tags.overlap(tags))


def _rrf(
    dense_rows: Sequence[Any],
    sparse_rows: Sequence[Any],
    top_k: int,
) -> list[SearchHit]:
    """Fuse dense + sparse result lists with reciprocal rank fusion."""
    scores: dict[str, float] = {}
    meta: dict[str, tuple[str, str, int, str]] = {}

    def add(rows: Sequence[Any]) -> None:
        for rank, row in enumerate(rows, start=1):
            key = str(row.id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            meta[key] = (str(row.document_id), row.text, int(row.ordinal), row.source_uri)

    add(dense_rows)
    add(sparse_rows)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        SearchHit(
            chunk_id=chunk_id,
            document_id=meta[chunk_id][0],
            text=meta[chunk_id][1],
            score=score,
            source_uri=meta[chunk_id][3],
            ordinal=meta[chunk_id][2],
        )
        for chunk_id, score in ranked
    ]
