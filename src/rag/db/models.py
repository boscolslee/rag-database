"""SQLAlchemy ORM models — the metadata/source-of-truth schema.

All document text, embeddings, query history, and feedback live in Postgres.
pgvector stores chunk embeddings in a dense ``Vector`` column with an HNSW
index for approximate nearest-neighbour search; a ``tsvector`` column backs
BM25 ranking for hybrid retrieval. Access control is enforced as a SQL array
overlap (``acl_tags && caller_tags``) inside the retrieval query — there is no
external vector DB and no metadata-filter layer (see ADR 0003).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY as PG_ARRAY
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from rag.config import settings


class Base(DeclarativeBase):
    """Declarative base for all models."""


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    source_uri: Mapped[str] = mapped_column(Text, nullable=False)
    document_type: Mapped[str] = mapped_column(String(16), nullable=False)
    owner_group: Mapped[str] = mapped_column(String(128), nullable=False)
    acl_tags: Mapped[list[str]] = mapped_column(PG_ARRAY(String), default=list)
    status: Mapped[str] = mapped_column(String(16), default="pending", nullable=False)
    ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    jobs: Mapped[list[Job]] = relationship(back_populates="document", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    hash: Mapped[str] = mapped_column(
        String(64), nullable=False
    )  # content hash → idempotent reindex

    # Dense embedding for ANN search (HNSW). Dimension comes from settings so a
    # provider swap (Qwen 1024 ↔ Jina 1024) doesn't require a model edit; the
    # actual column type is fixed by the initial migration to keep DDL stable.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(settings.embedding_dimension), nullable=True
    )

    # BM25 corpus for the sparse leg of hybrid search. Generated from ``text``
    # so it can never drift from the chunk content; GIN-indexed for fast
    # ``tsvector @@ plainto_tsquery`` lookups.
    tsv: Mapped[object] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', text)", persisted=True),
        nullable=True,
    )

    document: Mapped[Document] = relationship(back_populates="chunks")

    __table_args__ = (
        # One embedding per document position → idempotent re-ingest by hash.
        Index("ux_chunks_document_ordinal", "document_id", "ordinal", unique=True),
        Index("ux_chunks_hash", "hash"),
        # HNSW index for fast approximate nearest-neighbour on the dense vector.
        # `vector_cosine_ops` matches the cosine distance used at query time.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # GIN index for BM25 / tsvector matching.
        Index("ix_chunks_tsv_gin", "tsv", postgresql_using="gin"),
    )


class Query(Base):
    __tablename__ = "queries"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[str] = mapped_column(String(256), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    # Full retrieved payload (chunk_id, document_id, text, score, source_uri,
    # ordinal) so GET /query/{id} can replay exactly what was shown, incl. the
    # feedback loop. JSONB; default empty array.
    retrieved: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    answer: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    feedback: Mapped[list[Feedback]] = relationship(
        back_populates="query", cascade="all, delete-orphan"
    )


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    query_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("queries.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(String(256), nullable=False)
    rating: Mapped[str] = mapped_column(String(8), nullable=False)  # 'up' | 'down'
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    query: Mapped[Query] = relationship(back_populates="feedback")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    type: Mapped[str] = mapped_column(String(32), nullable=False)  # 'ingest' | 'delete'
    status: Mapped[str] = mapped_column(String(16), default="pending", nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship(back_populates="jobs")


__all__ = ["Base", "Document", "Chunk", "Query", "Feedback", "Job"]
