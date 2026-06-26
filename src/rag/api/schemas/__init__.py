"""Pydantic request/response models shared across the API.

Kept deliberately separate from ORM models (``rag.db.models``) so the API
contract evolves independently of the persistence schema.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


# ─────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────
class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    MARKDOWN = "markdown"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class FeedbackRating(str, Enum):
    UP = "up"
    DOWN = "down"


# ─────────────────────────────────────────────────────────────
# Documents & ingestion
# ─────────────────────────────────────────────────────────────
class DocumentCreate(BaseModel):
    """Metadata for an out-of-band document (e.g. URL to fetch)."""

    source_uri: str = Field(..., description="URI/path of the source document.")
    document_type: DocumentType
    owner_group: str = Field(..., description="Owning group, used for access control.")
    acl_tags: list[str] = Field(default_factory=list)


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    source_uri: str
    document_type: DocumentType
    owner_group: str
    acl_tags: list[str]
    status: JobStatus
    ingested_at: datetime | None = None


class IngestResponse(BaseModel):
    """Returned immediately after an upload — client polls for status."""

    document_id: UUID
    job_id: UUID
    status: JobStatus


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    job_id: UUID
    document_id: UUID
    status: JobStatus
    attempts: int
    error: str | None = None


# ─────────────────────────────────────────────────────────────
# Query / retrieval / synthesis
# ─────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    mode: str = Field(
        default="qa",
        description="'qa' returns a synthesized answer; 'search' returns raw passages.",
    )
    rerank: bool = True


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: UUID
    text: str
    score: float
    source_uri: str
    ordinal: int


class QueryResponse(BaseModel):
    query_id: UUID
    question: str
    answer: str | None = Field(default=None, description="None when mode='search'.")
    retrieved: list[RetrievedChunk]
    latency_ms: int


# ─────────────────────────────────────────────────────────────
# Feedback
# ─────────────────────────────────────────────────────────────
class FeedbackCreate(BaseModel):
    query_id: UUID
    rating: FeedbackRating
    comment: str | None = Field(default=None, max_length=4000)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    query_id: UUID
    rating: FeedbackRating
    comment: str | None
    created_at: datetime
