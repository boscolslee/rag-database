"""Zero-infra demo endpoints for the local UI.

The real ``POST /query`` needs Postgres + an embedding key + OpenRouter. These
endpoints back the demo UI with the deterministic :class:`FixtureRetriever`
(no DB, no keys) so the UI works the moment the API starts. Synthesized answers
degrade gracefully to "retrieval only" when ``OPENROUTER_API_KEY`` is unset.

Routes (mounted without a prefix — paths are fully qualified):
    POST /demo/query         — fixture retrieval (+ optional LLM synthesis)
    POST /demo/eval/run      — run the golden-set eval + write a report
    GET  /demo/eval/latest   — return the most recent eval report
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from rag.config import settings
from rag.core.exceptions import LLMError
from rag.core.logging import get_logger
from rag.eval.backends import FixtureRetriever, LlmAnswerer, NoneAnswerer
from rag.eval.report import write_report
from rag.eval.runner import run_eval

log = get_logger("rag.api.demo")

router = APIRouter()

# One shared fixture retriever — the corpus is read once, not per request.
_fixture_retriever: FixtureRetriever | None = None


def _retriever() -> FixtureRetriever:
    global _fixture_retriever
    if _fixture_retriever is None:
        _fixture_retriever = FixtureRetriever()
    return _fixture_retriever


# ── Schemas ──


class DemoRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    mode: Literal["qa", "search"] = "qa"


class DemoChunk(BaseModel):
    chunk_id: str
    document_id: str  # fixture ids are strings ("d-hr-handbook"), not UUIDs
    text: str
    score: float
    source_uri: str
    ordinal: int


class DemoQueryResponse(BaseModel):
    question: str
    answer: str | None = None
    retrieved: list[DemoChunk]
    latency_ms: int
    synthesized: bool = False  # False = retrieval-only (no LLM key / search mode)


class EvalItemRow(BaseModel):
    id: str
    recall_at_k: float
    reciprocal_rank: float
    ndcg: float


class EvalRunResponse(BaseModel):
    mode: str
    n_items: int
    recall_at_k: float
    mrr: float
    ndcg: float
    answer_exactness: float | None = None
    threshold: float
    passed: bool
    report_path: str | None = None
    items: list[EvalItemRow] = Field(default_factory=list)


class EvalLatestResponse(BaseModel):
    available: bool = False
    mode: str | None = None
    n_items: int | None = None
    recall_at_k: float | None = None
    mrr: float | None = None
    ndcg: float | None = None
    answer_exactness: float | None = None
    report_path: str | None = None
    items: list[EvalItemRow] = Field(default_factory=list)


# ── Routes ──


@router.post("/demo/query", response_model=DemoQueryResponse)
async def demo_query(request: DemoRequest) -> DemoQueryResponse:
    """Fixture retrieval over the seeded corpus (+ optional LLM synthesis)."""
    start = time.monotonic()
    top_k = request.top_k or settings.retrieval_top_k
    hits = await _retriever().retrieve(request.question, top_k)

    answer: str | None = None
    synthesized = False
    if request.mode == "qa" and hits and settings.openrouter_api_key.get_secret_value():
        try:
            answer = await LlmAnswerer().answer(request.question, hits)
            synthesized = answer is not None
        except LLMError as exc:
            log.warning("demo.synthesize_failed", error=exc.message)

    elapsed_ms = int((time.monotonic() - start) * 1000)
    return DemoQueryResponse(
        question=request.question,
        answer=answer,
        retrieved=[
            DemoChunk(
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                text=h.text,
                score=h.score,
                source_uri=h.source_uri,
                ordinal=h.ordinal,
            )
            for h in hits
        ],
        latency_ms=elapsed_ms,
        synthesized=synthesized,
    )


@router.post("/demo/eval/run", response_model=EvalRunResponse)
async def demo_eval_run() -> EvalRunResponse:
    """Run the golden-set fixture eval, write a report, return metrics."""
    result = await run_eval(
        mode="golden",
        top_k=settings.retrieval_top_k,
        retriever=_retriever(),
        answerer=NoneAnswerer(),
    )
    report_path = write_report(result)

    retrieval = result.retrieval
    assert retrieval is not None  # golden set is seeded → non-empty
    return EvalRunResponse(
        mode=result.mode,
        n_items=result.n_items,
        recall_at_k=retrieval.recall_at_k,
        mrr=retrieval.mrr,
        ndcg=retrieval.ndcg,
        answer_exactness=result.answer_exactness,
        threshold=settings.eval_recall_threshold,
        passed=retrieval.recall_at_k >= settings.eval_recall_threshold,
        report_path=str(report_path),
        items=[
            EvalItemRow(
                id=it.id,
                recall_at_k=it.recall_at_k,
                reciprocal_rank=it.reciprocal_rank,
                ndcg=it.ndcg,
            )
            for it in result.items
        ],
    )


@router.get("/demo/eval/latest", response_model=EvalLatestResponse)
async def demo_eval_latest() -> EvalLatestResponse:
    """Return the most recent eval report, or ``available: false``."""
    root = Path(settings.eval_report_dir)
    if not root.exists():
        return EvalLatestResponse(available=False)

    reports = sorted(root.glob("eval-*/result.json"), key=lambda p: p.stat().st_mtime)
    if not reports:
        return EvalLatestResponse(available=False)

    path = reports[-1]
    data = json.loads(path.read_text(encoding="utf-8"))
    retrieval = data.get("retrieval") or {}
    return EvalLatestResponse(
        available=True,
        mode=data.get("mode"),
        n_items=data.get("n_items"),
        recall_at_k=retrieval.get("recall_at_k"),
        mrr=retrieval.get("mrr"),
        ndcg=retrieval.get("ndcg"),
        answer_exactness=data.get("answer_exactness"),
        report_path=str(path.parent / "report.md"),
        items=[
            EvalItemRow(
                id=it.get("id", ""),
                recall_at_k=it.get("recall_at_k", 0.0),
                reciprocal_rank=it.get("reciprocal_rank", 0.0),
                ndcg=it.get("ndcg", 0.0),
            )
            for it in data.get("items", [])
        ],
    )


__all__ = ["router"]
