"""CI recall gate — runs the real fixture retriever over the seeded golden set.

This is the in-pytest gate that also runs in the `check` job (independent of the
separate `eval` CI job that runs ``scripts/run_eval.py``). It asserts the
deterministic fixture retriever clears the configured recall threshold over the
seeded golden set, so a regression in the RRF fusion or metric math fails the
build here too.
"""

from __future__ import annotations

import pytest

from rag.config import settings
from rag.eval.backends import FixtureRetriever, NoneAnswerer
from rag.eval.runner import run_eval

pytestmark = pytest.mark.unit


async def test_fixture_recall_clears_threshold() -> None:
    result = await run_eval(
        mode="golden",
        top_k=settings.retrieval_top_k,
        retriever=FixtureRetriever(),
        answerer=NoneAnswerer(),
    )
    assert result.retrieval is not None
    assert result.n_items > 0
    assert result.retrieval.recall_at_k >= settings.eval_recall_threshold, (
        f"recall gate failed: {result.retrieval.recall_at_k} " f"< {settings.eval_recall_threshold}"
    )


def test_fixture_retriever_is_deterministic() -> None:
    """Same question → same ranking across calls (no randomness, no infra)."""
    import asyncio

    r = FixtureRetriever()

    async def once() -> list[str]:
        return [h.chunk_id for h in await r.retrieve("What is the remote work policy?", 5)]

    a = asyncio.run(once())
    b = asyncio.run(once())
    assert a == b
    assert a  # non-empty
