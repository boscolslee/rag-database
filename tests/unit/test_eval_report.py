"""Unit tests for eval report rendering (JSON round-trip + Markdown)."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from rag.eval.judges import JudgeReport, JudgeVerdict
from rag.eval.metrics import RetrievalMetrics
from rag.eval.report import write_report
from rag.eval.runner import EvalResult, ItemResult

pytestmark = pytest.mark.unit


def _result() -> EvalResult:
    return EvalResult(
        mode="golden",
        retrieval=RetrievalMetrics(recall_at_k=0.9, mrr=0.8, ndcg=0.7, n_questions=2),
        answer_exactness=None,
        n_items=2,
        items=[
            ItemResult(id="q1", question="leave?", recall_at_k=1.0, reciprocal_rank=1.0, ndcg=1.0),
            ItemResult(id="q2", question="remote?", recall_at_k=0.8, reciprocal_rank=0.5, ndcg=0.6),
        ],
    )


def test_write_report_json_round_trips(tmp_path, capsys) -> None:
    result = _result()
    md_path = write_report(result, out_dir=tmp_path)
    out_dir = md_path.parent
    data = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert data["mode"] == "golden"
    assert data["n_items"] == 2
    assert data["retrieval"]["recall_at_k"] == 0.9
    assert [it["id"] for it in data["items"]] == ["q1", "q2"]
    # asdict symmetry
    assert data == asdict(result)
    # CI summary printed
    assert "recall@k=0.900" in capsys.readouterr().out


def test_markdown_contains_metrics_and_rows(tmp_path) -> None:
    md_path = write_report(_result(), out_dir=tmp_path)
    md = md_path.read_text(encoding="utf-8")
    assert "# Eval report" in md
    assert "recall@k: 0.900" in md
    assert "| q1 |" in md
    assert "| q2 |" in md


def test_markdown_judge_mode_has_judge_columns(tmp_path) -> None:
    result = EvalResult(
        mode="judge",
        retrieval=RetrievalMetrics(recall_at_k=1.0, mrr=1.0, ndcg=1.0, n_questions=1),
        answer_exactness=0.5,
        n_items=1,
        items=[
            ItemResult(
                id="q1",
                question="leave?",
                recall_at_k=1.0,
                reciprocal_rank=1.0,
                ndcg=1.0,
                answer_exactness=0.5,
                judge=JudgeReport(
                    faithfulness=JudgeVerdict(0.9, "ok"),
                    relevance=JudgeVerdict(0.8, "ok"),
                    answer_relevance=JudgeVerdict(0.7, "ok"),
                ),
            ),
        ],
    )
    md = write_report(result, out_dir=tmp_path).read_text(encoding="utf-8")
    assert "faith" in md and "relev" in md and "ans-rel" in md
    assert "0.90" in md and "0.70" in md
