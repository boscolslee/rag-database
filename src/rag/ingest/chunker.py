"""Chunker — split parsed sections into retrieval-sized chunks.

Token-based splitting with overlap, aware of section boundaries so chunks don't
span unrelated topics. tiktoken counts tokens for size decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.config import settings
from rag.ingest.loaders.base import ParsedSection


@dataclass(frozen=True)
class Chunk:
    """A single retrieval unit."""

    text: str
    ordinal: int
    document_id: str
    heading: str | None
    page: int | None
    token_count: int


class Chunker:
    """Token-aware chunker with section-boundary respect."""

    def __init__(self) -> None:
        self._chunk_size = settings.chunk_size
        self._overlap = settings.chunk_overlap

    def chunk(self, sections: list[ParsedSection], document_id: str) -> list[Chunk]:
        """Split sections into token-bounded chunks.

        TODO(phase-ingestion):
            1. Use tiktoken to tokenize each section's text.
            2. Slide a window of ``chunk_size`` tokens with ``overlap`` stride.
            3. NEVER merge across sections (preserve topic boundaries).
            4. Assign a monotonic ordinal per document.
            5. Compute a content hash per chunk for idempotent re-indexing.
        """
        raise NotImplementedError("Phase 1: token-based chunking")
