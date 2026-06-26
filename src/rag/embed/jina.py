"""Jina AI embeddings — documented fallback provider (HK-accessible).

OpenAI-compatible API. Selected by setting ``EMBEDDING_PROVIDER=jina``.
"""

from __future__ import annotations

from rag.config import settings
from rag.embed.base import Embedder


class JinaEmbedder(Embedder):
    """Dense embeddings from Jina (v3)."""

    def __init__(self) -> None:
        # TODO(phase-ingestion): validate JINA_API_KEY, build httpx client.
        self._base_url = settings.jina_base_url.rstrip("/")
        self._model = settings.jina_embedding_model
        self._dim = settings.embedding_dimension

    @property
    def dimension(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """TODO: POST {base_url}/embeddings, parse data[*].embedding."""
        raise NotImplementedError("Phase 1: wire Jina /embeddings HTTP call")
