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

import asyncio
import json
from dataclasses import dataclass

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rag.core.logging import get_logger
from rag.llm import get_llm
from rag.llm.prompts import (
    JUDGE_ANSWER_RELEVANCE,
    JUDGE_FAITHFULNESS,
    JUDGE_RELEVANCE,
)

log = get_logger("rag.eval.judges")

_JUDGE_SYSTEM = (
    "You are an expert evaluator for a retrieval-augmented generation system. "
    "Score strictly on the requested axis in the range 0.0 to 1.0. "
    'Reply ONLY with compact JSON: {"score": <float>, "reason": "<short>"}.'
)


class JudgeParseError(Exception):
    """Raised when a judge response cannot be parsed into a verdict."""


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
    """Grade a single answer along all three axes concurrently."""
    log.info("judge.run", question_len=len(question))
    llm = get_llm()
    faithfulness_p = JUDGE_FAITHFULNESS.format(context=context, answer=answer)
    relevance_p = JUDGE_RELEVANCE.format(question=question, context=context)
    answer_relevance_p = JUDGE_ANSWER_RELEVANCE.format(question=question, answer=answer)

    faith, rel, ans_rel = await asyncio.gather(
        _call_and_parse(llm, faithfulness_p),
        _call_and_parse(llm, relevance_p),
        _call_and_parse(llm, answer_relevance_p),
    )
    return JudgeReport(faithfulness=faith, relevance=rel, answer_relevance=ans_rel)


async def _call_and_parse(llm: object, user_prompt: str) -> JudgeVerdict:
    """Call the judge model, parse, and fall back to a 0.0 verdict on persistent failure."""
    try:
        return await _retryed_call(llm, user_prompt)
    except JudgeParseError:
        # All retries exhausted on unparseable JSON — degrade gracefully so one
        # bad judge response doesn't abort the whole eval run.
        return JudgeVerdict(score=0.0, reason="parse_failed")


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(JudgeParseError),
)
async def _retryed_call(llm: object, user_prompt: str) -> JudgeVerdict:
    """Call the judge model once; raise :class:`JudgeParseError` on bad JSON."""
    raw = await llm.judge(_JUDGE_SYSTEM, user_prompt)  # type: ignore[attr-defined]
    try:
        data = json.loads(raw)
        return JudgeVerdict(score=float(data["score"]), reason=str(data.get("reason", "")))
    except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        log.warning("judge.parse_failed", raw=raw[:200], error=str(exc))
        raise JudgeParseError(str(exc)) from exc


def _parse_verdict(raw: str) -> JudgeVerdict:
    """Parse a judge's JSON response into a JudgeVerdict (best-effort, public helper)."""
    try:
        data = json.loads(raw)
        return JudgeVerdict(score=float(data["score"]), reason=str(data.get("reason", "")))
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        log.warning("judge.parse_failed", raw=raw[:200])
        return JudgeVerdict(score=0.0, reason="parse_failed")


__all__ = ["JudgeParseError", "JudgeReport", "JudgeVerdict", "judge_answer"]
