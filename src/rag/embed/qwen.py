"""Qwen3-Embedding via Alibaba DashScope (OpenAI-compatible endpoint).

Default embedding provider — Hong Kong-accessible. Uses the OpenAI-compatible
``/embeddings`` route on DashScope, so the request/response shape mirrors the
OpenAI embeddings API.
"""

from __future__ import annotations

from tenacity import retry, stop_after_attempt, wait_exponential

from rag.config import settings
from rag.core.exceptions import EmbeddingError
from rag.core.logging import get_logger
from rag.embed.base import Embedder

log = get_logger("rag.embed.qwen")


class QwenEmbedder(Embedder):
    """Dense embeddings from Qwen3-Embedding-v3 via DashScope."""

    def __init__(self) -> None:
        key = settings.dashscope_api_key.get_secret_value()
        if not key:
            raise EmbeddingError(
                "DASHSCOPE_API_KEY is not set (required for the qwen embedder).",
                code="configuration_error",
            )
        self._base_url = settings.dashscope_base_url.rstrip("/")
        self._model = settings.qwen_embedding_model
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
        """POST a batch to DashScope's OpenAI-compatible /embeddings endpoint."""
        # TODO(phase-ingestion): implement the real HTTP call + response parsing.
        # Endpoint: POST {base_url}/embeddings
        # Body: {"model": self._model, "input": texts, "dimensions": self._dim,
        #        "encoding_format": "float"}
        # Parse data[*].embedding; raise EmbeddingError on non-200.
        log.info("qwen.embed", n_texts=len(texts), model=self._model)
        raise NotImplementedError("Phase 1: wire DashScope /embeddings HTTP call")
