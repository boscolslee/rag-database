"""initial schema with pgvector hybrid search

Revision ID: 0001
Revises:
Create Date: 2026-06-26

Creates the core metadata schema plus the pgvector hybrid-search surface:
- ``vector`` extension (provided by the pgvector/pgvector:pg16 image).
- ``chunks.embedding`` Vector column with an HNSW index (dense ANN).
- ``chunks.tsv`` generated tsvector with a GIN index (BM25).
- ACL array overlap is filtered in SQL at query time (no extra index needed).

Revision ID: 0001
Revises:
Create Date: 2026-06-26 00:00:00.000000
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import ARRAY as PG_ARRAY
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from rag.config import settings

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Enable the pgvector extension (idempotent; requires superuser or the
    # extension to be pre-installed in the image, which pgvector/pgvector is).
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", PG_UUID(as_uuid=True), primary_key=True),
        sa.Column("source_uri", sa.Text, nullable=False),
        sa.Column("document_type", sa.String(16), nullable=False),
        sa.Column("owner_group", sa.String(128), nullable=False),
        sa.Column("acl_tags", PG_ARRAY(sa.String), server_default="{}"),
        sa.Column("status", sa.String(16), server_default="pending", nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True)),
    )

    op.create_table(
        "chunks",
        sa.Column("id", PG_UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            PG_UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("ordinal", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("token_count", sa.Integer, nullable=False),
        sa.Column("hash", sa.String(64), nullable=False),
        # Dense embedding for ANN search. Dimension is fixed at migration time.
        sa.Column("embedding", Vector(settings.embedding_dimension), nullable=True),
        # BM25 corpus, GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
        # so it stays in sync with ``text``; GIN-indexed for BM25 matching.
        sa.Column(
            "tsv",
            TSVECTOR,
            sa.Computed("to_tsvector('english', text)", persisted=True),
            nullable=True,
        ),
    )

    op.create_index(
        "ux_chunks_document_ordinal",
        "chunks",
        ["document_id", "ordinal"],
        unique=True,
    )
    op.create_index("ux_chunks_hash", "chunks", ["hash"])

    op.create_index(
        "ix_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(
        "ix_chunks_tsv_gin",
        "chunks",
        ["tsv"],
        postgresql_using="gin",
    )

    op.create_table(
        "queries",
        sa.Column("id", PG_UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.String(256), nullable=False),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("retrieved_chunk_ids", PG_ARRAY(sa.String), server_default="{}"),
        sa.Column("answer", sa.Text),
        sa.Column("latency_ms", sa.Integer, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )

    op.create_table(
        "feedback",
        sa.Column("id", PG_UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "query_id",
            PG_UUID(as_uuid=True),
            sa.ForeignKey("queries.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.String(256), nullable=False),
        sa.Column("rating", sa.String(8), nullable=False),
        sa.Column("comment", sa.Text),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )

    op.create_table(
        "jobs",
        sa.Column("id", PG_UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            PG_UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer, server_default="0", nullable=False),
        sa.Column("error", sa.Text),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_table("jobs")
    op.drop_table("feedback")
    op.drop_table("queries")
    op.drop_index("ix_chunks_tsv_gin", table_name="chunks")
    op.drop_index("ix_chunks_embedding_hnsw", table_name="chunks")
    op.drop_index("ux_chunks_hash", table_name="chunks")
    op.drop_index("ux_chunks_document_ordinal", table_name="chunks")
    op.drop_table("chunks")
    op.drop_table("documents")
    op.execute("DROP EXTENSION IF EXISTS vector")
