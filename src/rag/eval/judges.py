"""LLM-as-judge — automated qualitative grading.

For each golden item, an LLM (separate model from synthesis — see
:attr:`settings.eval_judge_model`) grades the answer on three axes:

    - faithfulness:       are all claims grounded in retrieved context?
    - relevance:          is the retrieved context on-topic?
    - answer_relevance:   does the answer address the question?

Returns floats in [0, 1]. Less reproducible than the deterministic metrics, so
this runs on-demand (``make eval-judge``) rather than gating CI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from rag.core.logging import get_logger
from rag.llm import get_llm  # noqa: F401  # used by the Phase 3 implementation
from rag.llm.prompts import (  # noqa: F401  # used by the Phase 3 implementation
    JUDGE_ANSWER_RELEVANCE,
    JUDGE_FAITHFULNESS,
    JUDGE_RELEVANCE,
)

log = get_logger("rag.eval.judges")


@dataclass(frozen=True)
class JudgeVerdict:
    """A single graded axis."""

    score: float  # 0.0 to 1.0
    reason: str


@dataclass(frozen=True)
class JudgeReport:
    """Full judge output for one (question, context, answer) triple."""

    faithfulness: JudgeVerdict
    relevance: JudgeVerdict
    answer_relevance: JudgeVerdict


async def judge_answer(question: str, context: str, answer: str) -> JudgeReport:
    """Grade a single answer along all three axes.

    TODO(phase-eval): call get_llm().judge() with each prompt, parse the JSON
    response into JudgeVerdict. Use tenacity for retries on parse failures.
    """
    log.info("judge.run", question_len=len(question))
    raise NotImplementedError("Phase 3: wire judge prompts → LLM → parse")


def _parse_verdict(raw: str) -> JudgeVerdict:
    """Parse a judge's JSON response into a JudgeVerdict (best-effort)."""
    try:
        data = json.loads(raw)
        return JudgeVerdict(score=float(data["score"]), reason=str(data.get("reason", "")))
    except (json.JSONDecodeError, KeyError, ValueError):
        log.warning("judge.parse_failed", raw=raw[:200])
        return JudgeVerdict(score=0.0, reason="parse_failed")
