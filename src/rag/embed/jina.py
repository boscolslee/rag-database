"""Jina AI embeddings — documented fallback provider (HK-accessible).

OpenAI-compatible API. Selected by setting ``EMBEDDING_PROVIDER=jina``.
"""

from __future__ import annotations

from tenacity import retry, stop_after_attempt, wait_exponential

from rag.config import settings
from rag.core.exceptions import EmbeddingError
from rag.core.logging import get_logger
from rag.embed._http import post_embeddings
from rag.embed.base import Embedder

log = get_logger("rag.embed.jina")


class JinaEmbedder(Embedder):
    """Dense embeddings from Jina (v3)."""

    def __init__(self) -> None:
        key = settings.jina_api_key.get_secret_value()
        if not key:
            raise EmbeddingError(
                "JINA_API_KEY is not set (required for the jina embedder).",
                code="configuration_error",
            )
        self._base_url = settings.jina_base_url.rstrip("/")
        self._model = settings.jina_embedding_model
        self._headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        self._dim = settings.embedding_dimension

    @property
    def dimension(self) -> int:
        return self._dim

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """POST {base_url}/embeddings, parse data[*].embedding."""
        log.info("jina.embed", n_texts=len(texts), model=self._model)
        return await post_embeddings(
            base_url=self._base_url,
            headers=self._headers,
            model=self._model,
            texts=texts,
            dimension=self._dim,
        )
