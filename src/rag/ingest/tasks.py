"""Celery tasks — async ingestion entrypoints.

The FastAPI route enqueues ``ingest_document_task``; the worker picks it up,
calls the pipeline, and updates the job row. Retries are bounded so a poison
message won't loop forever.
"""

from __future__ import annotations

from celery import Task, shared_task

from rag.core.logging import get_logger
from rag.ingest.pipeline import ingest_document_sync

log = get_logger("rag.ingest.tasks")


@shared_task(  # type: ignore[untyped-decorator]  # celery @shared_task is untyped
    bind=True,
    name="rag.ingest.ingest_document",
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    acks_late=True,
)
def ingest_document_task(self: Task, document_id: str, source_uri: str, document_type: str) -> int:
    """Celery wrapper around :func:`ingest_document_sync`.

    On final failure the task is marked FAILED; the job-status poller surfaces
    the error to the API caller. ``acks_late=True`` ensures the message isn't
    acknowledged until the work actually completes (survives worker crashes).
    """
    log.info("task.start", document_id=document_id, task_id=self.request.id)
    try:
        n = ingest_document_sync(document_id, source_uri, document_type)
        log.info("task.success", document_id=document_id, chunks=n)
        return n
    except Exception:
        log.exception("task.failed", document_id=document_id)
        raise
