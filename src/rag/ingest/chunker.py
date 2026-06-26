"""Chunker — split parsed sections into retrieval-sized chunks.

Token-based splitting with overlap, aware of section boundaries so chunks don't
span unrelated topics. tiktoken counts tokens for size decisions.

The chunker never merges text across sections (preserving topic boundaries),
slides an overlapping window *within* a section when it exceeds ``chunk_size``,
and emits a content hash per chunk so re-ingestion of unchanged content is
idempotent at the store layer.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import tiktoken

from rag.config import settings
from rag.ingest.loaders.base import ParsedSection

# cl100k_base is a stable, widely-used BPE encoding; the exact encoding only
# affects token-count approximations, not correctness. Cached at module level.
_ENCODING: tiktoken.Encoding | None = None


def _get_encoding() -> tiktoken.Encoding:
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    return _ENCODING


@dataclass(frozen=True)
class Chunk:
    """A single retrieval unit produced by the chunker."""

    text: str
    ordinal: int
    document_id: str
    token_count: int
    content_hash: str
    heading: str | None = None
    page: int | None = None


class Chunker:
    """Token-aware chunker with section-boundary respect."""

    def __init__(self) -> None:
        self._chunk_size = settings.chunk_size
        self._overlap = settings.chunk_overlap

    def chunk(self, sections: list[ParsedSection], document_id: str) -> list[Chunk]:
        """Split sections into token-bounded chunks.

        - Each section is chunked independently (no cross-section merges).
        - Sections shorter than ``chunk_size`` tokens become a single chunk.
        - Longer sections slide an overlapping window (stride = size - overlap).
        - Ordinals are monotonic across the whole document.
        """
        if self._overlap >= self._chunk_size:
            raise ValueError(
                f"chunk_overlap ({self._overlap}) must be < chunk_size ({self._chunk_size})"
            )

        enc = _get_encoding()
        chunks: list[Chunk] = []
        ordinal = 0
        stride = self._chunk_size - self._overlap

        for section in sections:
            if not section.text.strip():
                continue
            tokens = enc.encode(section.text)
            if len(tokens) <= self._chunk_size:
                chunks.append(
                    self._make_chunk(section.text, ordinal, document_id, section, len(tokens))
                )
                ordinal += 1
                continue

            for start in range(0, len(tokens), stride):
                window = tokens[start : start + self._chunk_size]
                text = enc.decode(window)
                chunks.append(self._make_chunk(text, ordinal, document_id, section, len(window)))
                ordinal += 1
                if start + self._chunk_size >= len(tokens):
                    break

        return chunks

    @staticmethod
    def _make_chunk(
        text: str,
        ordinal: int,
        document_id: str,
        section: ParsedSection,
        token_count: int,
    ) -> Chunk:
        return Chunk(
            text=text,
            ordinal=ordinal,
            document_id=document_id,
            token_count=token_count,
            content_hash=_hash_text(text),
            heading=section.heading,
            page=section.page,
        )


def _hash_text(text: str) -> str:
    """Stable content hash (sha256) for idempotent re-indexing."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
