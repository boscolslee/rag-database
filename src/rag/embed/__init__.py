"""Embedding providers. ``get_embedder()`` returns the active backend."""

from __future__ import annotations

from rag.config import EmbeddingProvider, settings
from rag.embed.base import Embedder
from rag.embed.jina import JinaEmbedder
from rag.embed.qwen import QwenEmbedder


def get_embedder() -> Embedder:
    """Factory: return the configured embedding provider singleton.

    Cached at module import time via the lru_cache'd settings; tests override
    by monkeypatching this function or ``settings.embedding_provider``.
    """
    match settings.embedding_provider:
        case EmbeddingProvider.QWEN:
            return QwenEmbedder()
        case EmbeddingProvider.JINA:
            return JinaEmbedder()
    # Unreachable — Exhaustive match over the enum.
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")


__all__ = ["Embedder", "get_embedder"]
