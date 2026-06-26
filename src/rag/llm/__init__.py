"""LLM layer: OpenRouter chat client + prompt templates."""

from __future__ import annotations

from rag.llm.openrouter import OpenRouterClient


def get_llm() -> OpenRouterClient:
    """Return the shared OpenRouter client instance."""
    return OpenRouterClient()


__all__ = ["OpenRouterClient", "get_llm"]
