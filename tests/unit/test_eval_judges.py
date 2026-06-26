"""Unit tests for the LLM-as-judge (fake LLM — no network)."""

from __future__ import annotations

import json

import pytest

from rag.eval.judges import JudgeVerdict, _parse_verdict, judge_answer

pytestmark = pytest.mark.unit


class _FakeLLM:
    """Returns a JSON verdict keyed off which rubric the prompt belongs to."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def judge(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        low = user.lower()
        if "faithful" in low:
            return json.dumps({"score": 0.9, "reason": "all grounded"})
        if "how well the answer addresses" in low:
            return json.dumps({"score": 0.7, "reason": "mostly on topic"})
        # relevance rubric
        return json.dumps({"score": 0.8, "reason": "context on topic"})


async def test_judge_answer_grades_three_axes(monkeypatch) -> None:
    fake = _FakeLLM()
    monkeypatch.setattr("rag.eval.judges.get_llm", lambda: fake)

    report = await judge_answer("How much leave?", "[1] 20 days", "20 days [1]")

    assert report.faithfulness.score == pytest.approx(0.9)
    assert report.relevance.score == pytest.approx(0.8)
    assert report.answer_relevance.score == pytest.approx(0.7)
    # All three rubrics were formatted with the right fields.
    assert len(fake.calls) == 3
    bodies = " ".join(u for _, u in fake.calls)
    assert "20 days [1]" in bodies  # answer injected
    assert "How much leave?" in bodies  # question injected


def test_parse_verdict_falls_back_on_bad_json() -> None:
    v = _parse_verdict("not json at all")
    assert v.score == 0.0
    assert v.reason == "parse_failed"


def test_parse_verdict_parses_score_and_reason() -> None:
    v = _parse_verdict('{"score": 0.42, "reason": "weak"}')
    assert isinstance(v, JudgeVerdict)
    assert v.score == pytest.approx(0.42)
    assert v.reason == "weak"
