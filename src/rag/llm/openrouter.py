"""OpenRouter chat client — model-agnostic LLM gateway (HK-accessible).

OpenRouter exposes an OpenAI-compatible /chat/completions endpoint and routes
to many providers (OpenAI, Anthropic, Qwen, etc.) behind one key. This lets us
A/B models in the eval harness by changing one config value — a key selling
point of an eval-focused project.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from rag.config import settings
from rag.core.exceptions import LLMError
from rag.core.logging import get_logger
from rag.llm.prompts import SYNTHESIS_SYSTEM, SYNTHESIS_USER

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
        """Produce a grounded, cited answer from retrieved context."""
        log.info("llm.synthesize", model=model or self._model)
        messages = [
            {"role": "system", "content": SYNTHESIS_SYSTEM},
            {"role": "user", "content": SYNTHESIS_USER.format(context=context, question=question)},
        ]
        return await self._chat_completion(messages, model=model)

    async def stream_synthesize(self, question: str, context: str) -> AsyncIterator[str]:
        """Stream the synthesized answer token-by-token (SSE).

        TODO(phase-polish): wire OpenRouter's stream=true SSE chunks.
        """
        raise NotImplementedError("Phase 5: streaming completion")
        yield ""  # pragma: no cover  # makes this an async generator for typing

    async def judge(self, system_prompt: str, user_prompt: str) -> str:
        """Call the model with a judge prompt (used by the eval harness).

        Uses :attr:`settings.eval_judge_model` by default so the judge model
        can differ from the synthesis model (best practice — avoids a model
        grading its own output).
        """
        log.info("llm.judge", model=settings.eval_judge_model)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return await self._chat_completion(messages, model=settings.eval_judge_model)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def _chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None,
    ) -> str:
        """POST /chat/completions and return choices[0].message.content."""
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": model or self._model,
            "messages": messages,
            "temperature": 0.2,  # low temp for grounded factual answers
        }
        try:
            async with httpx.AsyncClient(timeout=60.0, headers=self._headers) as client:
                resp = await client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenRouter request to {url} failed: {exc}") from exc

        if resp.status_code != 200:
            raise LLMError(f"OpenRouter returned {resp.status_code}: {resp.text[:300]}")
        try:
            body = resp.json()
            return str(body["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Malformed OpenRouter response: {exc}") from exc
