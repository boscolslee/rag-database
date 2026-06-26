"""Eval runner — executes a golden-set run and collects results.

Two modes (see ``scripts/run_eval.py``):
    - ``golden``: deterministic retrieval + answer metrics (CI-gated).
    - ``judge``:  golden + LLM-as-judge over the same items (on-demand).

The runner is the orchestration layer; metrics live in :mod:`rag.eval.metrics`,
judge logic in :mod:`rag.eval.judges`, and the retrieval/answer backends it
calls are injectable (see :mod:`rag.eval.backends`).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from rag.core.logging import get_logger
from rag.eval.backends import (
    Answerer,
    FixtureRetriever,
    LlmAnswerer,
    NoneAnswerer,
    Retriever,
    format_context,
)
from rag.eval.golden import GoldenItem, load_golden
from rag.eval.judges import JudgeReport, judge_answer
from rag.eval.metrics import (
    RetrievalMetrics,
    aggregate_retrieval,
    answer_exactness,
    ndcg,
    recall_at_k,
    reciprocal_rank,
)

log = get_logger("rag.eval.runner")


@dataclass(frozen=True)
class ItemResult:
    """Metrics for one golden item."""

    id: str
    question: str
    retrieved_ids: list[str] = field(default_factory=list)
    expected_chunk_ids: list[str] = field(default_factory=list)
    recall_at_k: float = 0.0
    reciprocal_rank: float = 0.0
    ndcg: float = 0.0
    answer_exactness: float | None = None
    answer: str | None = None
    judge: JudgeReport | None = None


@dataclass(frozen=True)
class EvalResult:
    """The outcome of one eval run."""

    mode: str  # 'golden' | 'judge'
    retrieval: RetrievalMetrics | None
    answer_exactness: float | None
    items: list[ItemResult] = field(default_factory=list)
    n_items: int = 0


async def run_eval(
    mode: str,
    top_k: int,
    retriever: Retriever,
    answerer: Answerer,
) -> EvalResult:
    """Execute an eval run over the golden set.

    golden mode: retrieval metrics only (no LLM).
    judge mode: also synthesize an answer, score answer exactness, and run the
    3-axis LLM-as-judge per item.
    """
    log.info("eval.start", mode=mode, top_k=top_k)
    items: list[GoldenItem] = load_golden()
    if not items:
        log.warning("eval.empty")
        return EvalResult(mode=mode, retrieval=None, answer_exactness=None, items=[], n_items=0)

    item_results: list[ItemResult] = []
    pairs: list[tuple[list[str], list[str]]] = []
    for item in items:
        hits = await retriever.retrieve(item.question, top_k)
        retrieved_ids = [h.chunk_id for h in hits]
        pairs.append((retrieved_ids, item.expected_chunk_ids))

        answer: str | None = None
        ans_exact: float | None = None
        judge: JudgeReport | None = None
        if mode == "judge":
            answer = await answerer.answer(item.question, hits)
            if answer and item.expected_answer:
                ans_exact = answer_exactness(answer, item.expected_answer)
            if answer:
                judge = await judge_answer(item.question, format_context(hits), answer)

        item_results.append(
            ItemResult(
                id=item.id,
                question=item.question,
                retrieved_ids=retrieved_ids,
                expected_chunk_ids=item.expected_chunk_ids,
                recall_at_k=recall_at_k(retrieved_ids, item.expected_chunk_ids, top_k),
                reciprocal_rank=reciprocal_rank(retrieved_ids, item.expected_chunk_ids),
                ndcg=ndcg(retrieved_ids, item.expected_chunk_ids, top_k),
                answer_exactness=ans_exact,
                answer=answer,
                judge=judge,
            )
        )

    retrieval = aggregate_retrieval(pairs, top_k)
    exact_scores = [ir.answer_exactness for ir in item_results if ir.answer_exactness is not None]
    mean_exact = sum(exact_scores) / len(exact_scores) if exact_scores else None
    log.info(
        "eval.done",
        mode=mode,
        n_items=len(item_results),
        recall_at_k=retrieval.recall_at_k,
        mrr=retrieval.mrr,
        ndcg=retrieval.ndcg,
    )
    return EvalResult(
        mode=mode,
        retrieval=retrieval,
        answer_exactness=mean_exact,
        items=item_results,
        n_items=len(item_results),
    )


def run_eval_sync(
    mode: str = "golden",
    top_k: int = 8,
    retriever: Retriever | None = None,
    answerer: Answerer | None = None,
) -> EvalResult:
    """Sync entrypoint for CLI / CI use.

    Defaults to the deterministic :class:`FixtureRetriever` (no infra) and, in
    judge mode, the :class:`LlmAnswerer` (needs an OpenRouter key); golden mode
    uses :class:`NoneAnswerer` so no LLM is called.
    """
    retr = retriever or FixtureRetriever()
    ans = answerer or (LlmAnswerer() if mode == "judge" else NoneAnswerer())
    return asyncio.run(run_eval(mode=mode, top_k=top_k, retriever=retr, answerer=ans))


__all__ = ["EvalResult", "ItemResult", "run_eval", "run_eval_sync"]
