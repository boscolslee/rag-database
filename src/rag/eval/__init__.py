"""Evaluation harness — golden-set + LLM-as-judge for RAG quality.

Two tiers:
    - Deterministic (CI-gated): recall@k, MRR, NDCG, answer exactness.
    - Qualitative (on-demand):  faithfulness, relevance, answer_relevance
      via a separate LLM-as-judge model.
"""

from rag.eval.golden import GoldenItem, load_golden
from rag.eval.judges import JudgeReport, JudgeVerdict, judge_answer
from rag.eval.metrics import RetrievalMetrics
from rag.eval.report import write_report
from rag.eval.runner import EvalResult, run_eval, run_eval_sync

__all__ = [
    "GoldenItem",
    "JudgeReport",
    "JudgeVerdict",
    "RetrievalMetrics",
    "EvalResult",
    "judge_answer",
    "load_golden",
    "run_eval",
    "run_eval_sync",
    "write_report",
]
