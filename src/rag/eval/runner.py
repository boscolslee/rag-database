"""Eval runner — executes a golden-set run and collects results.

Two modes (see ``scripts/run_eval.py``):
    - ``golden``: deterministic retrieval + answer metrics (CI-gated).
    - ``judge``:  golden + LLM-as-judge over the same items (on-demand).

The runner is the orchestration layer; metrics live in :mod:`rag.eval.metrics`
and judge logic in :mod:`rag.eval.judges`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from rag.core.logging import get_logger
from rag.eval.golden import GoldenItem, load_golden
from rag.eval.judges import JudgeReport
from rag.eval.metrics import RetrievalMetrics

log = get_logger("rag.eval.runner")


@dataclass(frozen=True)
class EvalResult:
    """The outcome of one eval run."""

    mode: str  # 'golden' | 'judge'
    retrieval: RetrievalMetrics | None
    answer_exactness: float | None
    judge_reports: list[JudgeReport] = field(default_factory=list)
    n_items: int = 0


async def run_eval(mode: str = "golden", top_k: int = 8) -> EvalResult:
    """Execute an eval run.

    TODO(phase-eval):
        golden mode:
            1. load_golden().
            2. For each item: run retrieval (as the system would for the query),
               collect retrieved chunk ids.
            3. Compute RetrievalMetrics + answer exactness.
        judge mode:
            golden + call judges.judge_answer() for each item.
    """
    log.info("eval.start", mode=mode, top_k=top_k)
    items: list[GoldenItem] = load_golden()
    if not items:
        log.warning("eval.empty")
    raise NotImplementedError("Phase 3: orchestrate golden/judge eval")


def run_eval_sync(mode: str = "golden", top_k: int = 8) -> EvalResult:
    """Sync entrypoint for CLI / CI use."""
    return asyncio.run(run_eval(mode=mode, top_k=top_k))
