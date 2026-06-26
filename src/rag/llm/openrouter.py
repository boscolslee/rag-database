"""OpenRouter chat client — model-agnostic LLM gateway (HK-accessible).

OpenRouter exposes an OpenAI-compatible /chat/completions endpoint and routes
to many providers (OpenAI, Anthropic, Qwen, etc.) behind one key. This lets us
A/B models in the eval harness by changing one config value — a key selling
point of an eval-focused project.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from rag.config import settings
from rag.core.exceptions import LLMError
from rag.core.logging import get_logger

log = get_logger("rag.llm.openrouter")


class OpenRouterClient:
    """Thin async wrapper over OpenRouter's /chat/completions endpoint."""

    def __init__(self) -> None:
        key = settings.openrouter_api_key.get_secret_value()
        if not key:
            raise LLMError(
                "OPENROUTER_API_KEY is not set.",
                code="configuration_error",
            )
        self._base_url = settings.openrouter_base_url.rstrip("/")
        self._model = settings.openrouter_chat_model
        self._headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    async def synthesize(
        self,
        question: str,
        context: str,
        *,
        model: str | None = None,
    ) -> str:
        """Produce a grounded, cited answer from retrieved context.

        TODO(phase-retrieval): POST {base_url}/chat/completions with
        SYNTHESIS_SYSTEM + SYNTHESIS_USER.format(...). Return choices[0].message.
        """
        log.info("llm.synthesize", model=model or self._model)
        raise NotImplementedError("Phase 2: wire OpenRouter /chat/completions")

    async def stream_synthesize(self, question: str, context: str) -> AsyncIterator[str]:
        """Stream the synthesized answer token-by-token (SSE)."""
        raise NotImplementedError("Phase 2: streaming completion")

    async def judge(self, system_prompt: str, user_prompt: str) -> str:
        """Call the model with a judge prompt (used by the eval harness).

        Uses :attr:`settings.eval_judge_model` by default so the judge model
        can differ from the synthesis model (best practice — avoids a model
        grading its own output).
        """
        raise NotImplementedError("Phase 3: wire judge completion")
