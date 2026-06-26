"""Document ingestion endpoints.

Upload a file (multipart) → POST /documents records a row, enqueues a Celery
ingestion job, and returns immediately. Clients poll GET /documents/{id}/status.
"""

from __future__ import annotations

from fastapi import APIRouter, File, Response, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from rag.api.schemas import DocumentResponse, IngestResponse, JobStatusResponse
from rag.core.exceptions import NotFoundError
from rag.core.security import Caller
from rag.deps import CurrentCaller, DBSession

router = APIRouter()


@router.post("", response_model=IngestResponse, status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> IngestResponse:
    """Accept an uploaded file and enqueue async ingestion.

    TODO(phase-ingestion):
        1. Persist a ``Document`` row (status=pending) + a ``Job`` row.
        2. Stream the upload to object storage / local data dir.
        3. Enqueue ``rag.ingest.tasks.ingest_document`` with the document id.
        4. Return the document id + job id so the client can poll.
    """
    raise NotImplementedError("Phase 1: wire upload → DB row → Celery task")


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str, db: AsyncSession = DBSession) -> DocumentResponse:
    """Fetch a single document's metadata."""
    raise NotImplementedError("Phase 1: select from documents by id")


@router.get("/{document_id}/status", response_model=JobStatusResponse)
async def get_status(document_id: str, db: AsyncSession = DBSession) -> JobStatusResponse:
    """Poll the ingestion job status for a document."""
    raise NotImplementedError("Phase 1: select latest job by document id")


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: str, db: AsyncSession = DBSession) -> Response:
    """Delete a document: remove its chunks/vectors and the metadata row.

    TODO(phase-ingestion): delete chunks (cascade) then the document row.
    """
    raise NotFoundError(f"Document {document_id} deletion not implemented")
