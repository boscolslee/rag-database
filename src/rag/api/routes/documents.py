"""Document ingestion endpoints.

Upload a file (multipart) → POST /documents persists a ``Document`` + ``Job``
row, streams the bytes to ``data/ingested/``, enqueues a Celery ingestion job,
and returns immediately (202). Clients poll GET /documents/{id}/status.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.api.schemas import (
    DocumentResponse,
    DocumentType,
    IngestResponse,
    JobStatus,
    JobStatusResponse,
)
from rag.core.exceptions import NotFoundError, ValidationError
from rag.core.security import Caller
from rag.db.models import Document, Job
from rag.deps import CurrentCaller, DBSession
from rag.ingest.tasks import ingest_document_task

router = APIRouter()

_EXT_TO_TYPE = {
    ".pdf": DocumentType.PDF,
    ".docx": DocumentType.DOCX,
    ".html": DocumentType.HTML,
    ".htm": DocumentType.HTML,
    ".md": DocumentType.MARKDOWN,
    ".markdown": DocumentType.MARKDOWN,
}


@router.post("", response_model=IngestResponse, status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    owner_group: str = Form(...),
    acl_tags: str = Form("all"),
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> IngestResponse:
    """Accept an uploaded file and enqueue async ingestion."""
    document_type = _detect_type(file.filename)
    doc_id = uuid4()
    ext = Path(file.filename or "").suffix
    dest = Path("data/ingested") / f"{doc_id}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)

    content = await file.read()
    dest.write_bytes(content)

    tags = [t.strip() for t in acl_tags.split(",") if t.strip()]
    doc = Document(
        id=doc_id,
        source_uri=str(dest),
        document_type=document_type.value,
        owner_group=owner_group,
        acl_tags=tags,
        status=JobStatus.PENDING.value,
    )
    job = Job(document_id=doc_id, type="ingest", status=JobStatus.PENDING.value, attempts=0)
    db.add(doc)
    db.add(job)
    await db.commit()

    ingest_document_task.delay(str(doc_id), str(dest), document_type.value)
    return IngestResponse(document_id=doc_id, job_id=job.id, status=JobStatus.PENDING)


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: UUID, db: AsyncSession = DBSession) -> DocumentResponse:
    """Fetch a single document's metadata."""
    doc = await db.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found")
    return DocumentResponse.model_validate(doc)


@router.get("/{document_id}/status", response_model=JobStatusResponse)
async def get_status(document_id: UUID, db: AsyncSession = DBSession) -> JobStatusResponse:
    """Poll the ingestion job status for a document (latest job wins)."""
    stmt = (
        select(Job).where(Job.document_id == document_id).order_by(Job.created_at.desc()).limit(1)
    )
    job = (await db.execute(stmt)).scalar_one_or_none()
    if job is None:
        raise NotFoundError(f"No job for document {document_id}")
    return JobStatusResponse.model_validate(job)


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: UUID, db: AsyncSession = DBSession, caller: Caller = CurrentCaller
) -> Response:
    """Delete a document and its chunks (cascade removes vectors/tsv).

    TODO(phase-feedback): enforce ownership/ACL before deleting.
    """
    doc = await db.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found")
    await db.delete(doc)  # ORM cascade removes chunks; tsv/embedding go with them
    await db.commit()
    return Response(status_code=204)


def _detect_type(filename: str | None) -> DocumentType:
    if not filename:
        raise ValidationError("Filename is required to detect document type")
    ext = Path(filename).suffix.lower()
    document_type = _EXT_TO_TYPE.get(ext)
    if document_type is None:
        raise ValidationError(f"Unsupported file extension: {ext!r}")
    return document_type
