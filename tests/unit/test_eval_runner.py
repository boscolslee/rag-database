"""Unit tests for the eval runner (fake retriever/answerer — no DB, no LLM)."""

from __future__ import annotations

import json

import pytest

from rag.eval.backends import NoneAnswerer
from rag.eval.golden import GoldenItem
from rag.eval.runner import run_eval
from rag.retrieve.store import SearchHit

pytestmark = pytest.mark.unit


def _hits(ids: list[str]) -> list[SearchHit]:
    return [
        SearchHit(
            chunk_id=cid,
            document_id="d",
            text=f"text for {cid}",
            score=1.0 / (i + 1),
            source_uri="x.md",
            ordinal=i,
        )
        for i, cid in enumerate(ids)
    ]


class _FakeRetriever:
    """Returns a canned ranked list per question."""

    def __init__(self, ranking: dict[str, list[str]]) -> None:
        self._ranking = ranking

    async def retrieve(self, question: str, top_k: int) -> list[SearchHit]:
        return _hits(self._ranking.get(question, [])[:top_k])


def _items() -> list[GoldenItem]:
    return [
        GoldenItem(
            id="q1", question="leave?", expected_answer="20 days", expected_chunk_ids=["c1"]
        ),
        GoldenItem(id="q2", question="remote?", expected_answer=None, expected_chunk_ids=["c2"]),
    ]


def _patch_golden(monkeypatch, items: list[GoldenItem]) -> None:
    monkeypatch.setattr("rag.eval.runner.load_golden", lambda: items)


async def test_golden_mode_aggregates_retrieval(monkeypatch) -> None:
    _patch_golden(monkeypatch, _items())
    retriever = _FakeRetriever(
        {"leave?": ["c1", "c3"], "remote?": ["c3", "c2"]}  # q2 expected c2 ranked #2
    )
    result = await run_eval("golden", top_k=2, retriever=retriever, answerer=NoneAnswerer())

    assert result.n_items == 2
    by_id = {it.id: it for it in result.items}
    assert by_id["q1"].recall_at_k == 1.0
    assert by_id["q1"].reciprocal_rank == 1.0
    assert by_id["q2"].recall_at_k == 1.0  # c2 in top-2
    assert by_id["q2"].reciprocal_rank == 0.5  # c2 at rank 2
    assert by_id["q1"].answer_exactness is None  # golden mode → no answer
    assert by_id["q1"].judge is None

    agg = result.retrieval
    assert agg is not None
    assert agg.n_questions == 2
    assert agg.recall_at_k == 1.0
    assert agg.mrr == 0.75  # (1.0 + 0.5) / 2
    assert result.answer_exactness is None


class _FixedAnswerer:
    """Always returns the same answer (judge-mode test stand-in)."""

    def __init__(self, answer: str) -> None:
        self._answer = answer

    async def answer(self, question: str, hits: list[SearchHit]) -> str | None:
        _ = question, hits
        return self._answer


class _JsonLLM:
    async def judge(self, system: str, user: str) -> str:
        _ = system, user
        return json.dumps({"score": 0.8, "reason": "ok"})


async def test_judge_mode_scores_answer_and_runs_judge(monkeypatch) -> None:
    _patch_golden(monkeypatch, _items())
    monkeypatch.setattr("rag.eval.judges.get_llm", lambda: _JsonLLM())
    retriever = _FakeRetriever({"leave?": ["c1"], "remote?": ["c2"]})
    # q1 expected_answer "20 days"; answerer returns an overlapping answer.
    result = await run_eval(
        "judge", top_k=2, retriever=retriever, answerer=_FixedAnswerer("20 days of leave")
    )

    by_id = {it.id: it for it in result.items}
    assert by_id["q1"].answer == "20 days of leave"
    assert by_id["q1"].answer_exactness is not None
    assert by_id["q1"].answer_exactness > 0.0
    assert by_id["q1"].judge is not None
    assert by_id["q1"].judge.faithfulness.score == pytest.approx(0.8)
    # q2 has no expected_answer → no exactness even though an answer was produced.
    assert by_id["q2"].answer_exactness is None
    # Mean answer exactness over items that have one (only q1).
    assert result.answer_exactness == by_id["q1"].answer_exactness
