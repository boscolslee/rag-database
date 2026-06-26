"""Embedding provider abstraction.

All embedding backends implement :class:`Embedder`, so the ingestion pipeline
and retrieval layer are provider-agnostic. The active backend is chosen by the
``EMBEDDING_PROVIDER`` env var (see :mod:`rag.config`). Qwen (DashScope) is the
default; Jina is the fallback — both are Hong Kong-accessible.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class Embedder(ABC):
    """Contract for dense embedding providers used by the indexing pipeline.

    Implementations must be stateless across calls (no per-batch state) so they
    can be safely shared by the ingestion worker and the eval harness.
    """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """The dimensionality of the vectors this embedder produces."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts → list of dense vectors (one per input)."""
        raise NotImplementedError

    async def embed_one(self, text: str) -> list[float]:
        """Convenience wrapper for single-text embedding."""
        return (await self.embed([text]))[0]
