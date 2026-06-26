"""Ingestion pipeline — orchestrates load → chunk → embed → upsert.

This is the single place the four stages are wired together. The Celery task
(``rag.ingest.tasks``) is a thin async-to-sync wrapper around this pipeline.
Keeping orchestration separate from the task boundary makes it testable without
a running broker.
"""

from __future__ import annotations

import asyncio

from rag.core.logging import get_logger
from rag.embed import get_embedder  # noqa: F401  # used by the Phase 1 implementation
from rag.ingest.chunker import Chunker  # noqa: F401  # used by the Phase 1 implementation
from rag.ingest.loaders import get_loader  # noqa: F401  # used by the Phase 1 implementation
from rag.retrieve import get_store  # noqa: F401  # used by the Phase 1 implementation

log = get_logger("rag.ingest.pipeline")


async def ingest_document(document_id: str, source_uri: str, document_type: str) -> int:
    """Run the full ingestion pipeline for one document.

    Returns the number of chunks indexed. Raises on any stage failure — the
    Celery task layer translates that into a FAILED job + retry policy.

    TODO(phase-ingestion): implement the four stages:
        1. load:  fetch bytes from source_uri, parse via get_loader.
        2. chunk: Chunker.chunk(sections, document_id).
        3. embed: get_embedder().embed(chunk texts) in batches.
        4. upsert: get_store().upsert(records) to Pinecone.
    Also: persist chunk rows + content hashes to Postgres for idempotent
    re-indexing, and update the Document.status to SUCCEEDED atomically.
    """
    log.info("ingest.start", document_id=document_id, document_type=document_type)

    # Stage 1 — load:   sections = get_loader(document_type).load(source_uri)
    # Stage 2 — chunk:  chunks = Chunker().chunk(sections, document_id)
    # Stage 3 — embed:  vectors = await get_embedder().embed([c.text for c in chunks])
    # Stage 4 — upsert: await get_store().upsert(records)
    raise NotImplementedError("Phase 1: wire load→chunk→embed→upsert")


def ingest_document_sync(document_id: str, source_uri: str, document_type: str) -> int:
    """Sync entrypoint for Celery (Celery tasks are sync by default)."""
    return asyncio.run(ingest_document(document_id, source_uri, document_type))
