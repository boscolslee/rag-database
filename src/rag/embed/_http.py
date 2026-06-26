"""Shared HTTP helper for OpenAI-compatible ``/embeddings`` endpoints.

Both Qwen (DashScope) and Jina speak the OpenAI embeddings request/response
shape, so the HTTP + parsing logic is factored out here. Each provider supplies
its base URL, auth headers, model name, and target dimension.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from rag.core.exceptions import EmbeddingError

DEFAULT_TIMEOUT = 30.0


async def post_embeddings(
    *,
    base_url: str,
    headers: Mapping[str, str],
    model: str,
    texts: list[str],
    dimension: int | None,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[list[float]]:
    """POST a batch to ``{base_url}/embeddings`` and parse the vectors.

    Returns one vector per input text, ordered to match ``texts``. Raises
    :class:`EmbeddingError` on transport failure, non-200 status, or a
    malformed body — the embedder's retry policy decides whether to retry.
    """
    if not texts:
        return []

    url = f"{base_url}/embeddings"
    payload: dict[str, Any] = {"model": model, "input": texts, "encoding_format": "float"}
    if dimension:
        payload["dimensions"] = dimension

    try:
        async with httpx.AsyncClient(timeout=timeout, headers=dict(headers)) as client:
            resp = await client.post(url, json=payload)
    except httpx.HTTPError as exc:
        raise EmbeddingError(f"Embedding request to {url} failed: {exc}") from exc

    if resp.status_code != 200:
        raise EmbeddingError(
            f"Embedding API {model} returned {resp.status_code}: {resp.text[:300]}"
        )

    try:
        body = resp.json()
        data: list[dict[str, Any]] = list(body.get("data", []))
        if len(data) != len(texts):
            raise EmbeddingError(
                f"Embedding count mismatch: requested {len(texts)}, got {len(data)}"
            )
        data.sort(key=lambda d: d.get("index", 0))
        return [list(map(float, d["embedding"])) for d in data]
    except (ValueError, KeyError, TypeError) as exc:
        raise EmbeddingError(f"Malformed embedding response from {model}: {exc}") from exc
