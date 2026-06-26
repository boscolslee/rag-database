"""Deterministic retrieval + answer metrics.

These are the CI-gated metrics — reproducible, no LLM calls, so PRs that regress
retrieval quality fail the build. All are implemented as pure functions over
ranked lists, so they're trivially unit-testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregated retrieval metrics over the golden set."""

    recall_at_k: float
    mrr: float  # Mean Reciprocal Rank
    ndcg: float  # Normalized Discounted Cumulative Gain
    n_questions: int


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Fraction of relevant items found in the top-k retrieved.

    TODO(phase-eval): |relevant ∩ retrieved[:k]| / |relevant| (0 if no relevant).
    """
    raise NotImplementedError("Phase 3: recall@k")


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    """1/rank of the first relevant item, else 0."""
    raise NotImplementedError("Phase 3: MRR")


def ndcg(retrieved: list[str], relevant: list[str], k: int | None = None) -> float:
    """Normalized DCG. Binary relevance (1 if in relevant set).

    TODO(phase-eval): DCG = sum(rel_i / log2(i+1)); iDCG = ideal ordering;
    NDCG = DCG / iDCG.
    """
    raise NotImplementedError("Phase 3: NDCG")


def answer_exactness(predicted: str, expected: str) -> float:
    """Token-overlap (F1) between predicted and expected answers.

    A cheap, deterministic proxy for answer correctness; the LLM-as-judge
    handles semantic correctness in the on-demand eval.
    """
    raise NotImplementedError("Phase 3: token-F1 answer exactness")


def aggregate_retrieval(results: list[tuple[list[str], list[str]]], k: int) -> RetrievalMetrics:
    """Aggregate per-query (retrieved, relevant) pairs into mean metrics.

    TODO(phase-eval): mean of recall_at_k, reciprocal_rank, ndcg across pairs.
    """
    _ = math  # placeholder to demonstrate the import is intentional
    raise NotImplementedError("Phase 3: aggregate retrieval metrics")
