"""Ingestion layer: loaders, chunker, pipeline, Celery tasks."""

from rag.ingest.chunker import Chunk, Chunker
from rag.ingest.pipeline import ingest_document, ingest_document_sync
from rag.ingest.tasks import ingest_document_task

__all__ = [
    "Chunk",
    "Chunker",
    "ingest_document",
    "ingest_document_sync",
    "ingest_document_task",
]
