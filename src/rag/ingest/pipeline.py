"""Ingestion pipeline — orchestrates load → chunk → embed → upsert.

This is the single place the four stages are wired together. The Celery task
(:mod:`rag.ingest.tasks`) is a thin sync wrapper that calls
:func:`ingest_document_sync`; keeping orchestration separate from the task
boundary makes it testable without a running broker.

Job status transitions (pending → running → succeeded/failed) are managed here
so the API status-poll endpoint reflects worker progress truthfully.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.core.exceptions import IngestionError
from rag.core.logging import get_logger
from rag.db.models import Chunk as ChunkModel
from rag.db.models import Document, Job
from rag.db.session import get_session_factory
from rag.embed import get_embedder
from rag.ingest.chunker import Chunker
from rag.ingest.loaders import get_loader
from rag.retrieve import get_store

log = get_logger("rag.ingest.pipeline")

# Status literals shared with the ORM str columns (see rag.api.schemas.JobStatus).
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"


async def ingest_document(document_id: str, source_uri: str, document_type: str) -> int:
    """Run the full ingestion pipeline for one document.

    Owns its own DB session (the Celery worker has no request scope) and drives
    the job row through running → succeeded/failed. Returns the number of
    chunks indexed. Re-raises so the Celery retry policy can act on failure.
    """
    factory = get_session_factory()
    try:
        async with factory() as db:
            await _set_job_status(db, document_id, STATUS_RUNNING)
            await db.commit()
            n = await _run_pipeline(db, document_id, source_uri, document_type)
            await db.commit()
            await _set_job_status(db, document_id, STATUS_SUCCEEDED)
            await db.commit()
            return n
    except Exception as exc:
        log.exception("ingest.failed", document_id=document_id)
        # Fresh session: the pipeline's session may be rolled back / unusable.
        async with factory() as db2:
            await _set_job_status(db2, document_id, STATUS_FAILED, error=str(exc)[:1000])
            await db2.commit()
        raise


def ingest_document_sync(document_id: str, source_uri: str, document_type: str) -> int:
    """Sync entrypoint for Celery (Celery tasks are sync by default)."""
    return asyncio.run(ingest_document(document_id, source_uri, document_type))


async def _run_pipeline(
    db: AsyncSession, document_id: str, source_uri: str, document_type: str
) -> int:
    """Load → chunk → embed → upsert, marking the document succeeded."""
    doc = await db.get(Document, UUID(document_id))
    if doc is None:
        raise IngestionError(f"Document {document_id} not found")

    # Stage 1 — load
    raw = await _load_source(source_uri)
    sections = get_loader(document_type).load(raw)
    log.info("ingest.loaded", document_id=document_id, sections=len(sections))

    # Stage 2 — chunk
    chunks = Chunker().chunk(sections, document_id)
    log.info("ingest.chunked", document_id=document_id, chunks=len(chunks))

    # Stage 3 — embed (batched)
    embedder = get_embedder()
    vectors = await embedder.embed([c.text for c in chunks]) if chunks else []

    # Stage 4 — upsert (delete-then-insert keeps the index clean per document)
    orm_chunks = [_to_orm(c, document_id, vec) for c, vec in zip(chunks, vectors, strict=True)]
    store = get_store()
    await store.delete_by_document(db, document_id)
    await store.upsert(db, orm_chunks)

    doc.status = STATUS_SUCCEEDED
    doc.ingested_at = datetime.now(UTC)
    await db.flush()
    return len(orm_chunks)


async def _load_source(source_uri: str) -> bytes:
    """Fetch raw bytes from a local path or an http(s) URL."""
    if source_uri.startswith(("http://", "https://")):
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.get(source_uri)
        except httpx.HTTPError as exc:
            raise IngestionError(f"Failed to fetch {source_uri}: {exc}") from exc
        if resp.status_code != 200:
            raise IngestionError(f"Fetch {source_uri} returned {resp.status_code}")
        return resp.content

    # Local path (the upload route saves under data/ingested/).
    path = _resolve_local_path(source_uri)
    if not path.exists():
        raise IngestionError(f"Source file not found: {source_uri}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise IngestionError(f"Failed to read {source_uri}: {exc}") from exc


def _resolve_local_path(source_uri: str) -> Path:
    path = Path(source_uri)
    return path if path.is_absolute() else Path("data/ingested") / path


def _to_orm(chunk: object, document_id: str, vector: list[float]) -> ChunkModel:
    """Map a chunker Chunk to an ORM row (embedding attached)."""
    return ChunkModel(
        id=uuid4(),
        document_id=UUID(document_id),
        ordinal=chunk.ordinal,  # type: ignore[attr-defined]
        text=chunk.text,  # type: ignore[attr-defined]
        token_count=chunk.token_count,  # type: ignore[attr-defined]
        hash=chunk.content_hash,  # type: ignore[attr-defined]
        embedding=vector,
    )


async def _set_job_status(
    db: AsyncSession, document_id: str, status: str, error: str | None = None
) -> None:
    """Update the latest job row for a document (created by the upload route)."""
    stmt = (
        select(Job)
        .where(Job.document_id == UUID(document_id))
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    job = (await db.execute(stmt)).scalar_one_or_none()
    if job is None:
        log.warning("ingest.job_missing", document_id=document_id)
        return
    job.status = status
    if status == STATUS_RUNNING:
        job.attempts += 1
    if error is not None:
        job.error = error
    elif status == STATUS_SUCCEEDED:
        job.error = None


__all__ = ["ingest_document", "ingest_document_sync"]
