"""Deterministic retrieval + answer metrics.

These are the CI-gated metrics — reproducible, no LLM calls, so PRs that regress
retrieval quality fail the build. All are implemented as pure functions over
ranked lists, so they're trivially unit-testable.

Conventions
-----------
- ``retrieved`` is a ranked list of chunk ids (best first) returned by retrieval.
- ``relevant`` is the golden set of chunk ids that *should* have been retrieved.
- Relevance is binary: a retrieved id is relevant iff it is in ``relevant``.
- All metrics return floats in ``[0, 1]`` (``1.0`` = perfect).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregated retrieval metrics over the golden set."""

    recall_at_k: float
    mrr: float  # Mean Reciprocal Rank
    ndcg: float  # Normalized Discounted Cumulative Gain
    n_questions: int


# Word tokenizer: lowercase, split on non-alphanumeric runs. Shared by the
# token-F1 answer metric and the fixture retriever's overlap scoring.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase + word-tokenize ``text`` into a list of tokens."""
    return _TOKEN_RE.findall(text.lower())


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Fraction of relevant items found in the top-k retrieved.

    Returns 0.0 when there are no relevant items (nothing to recall) or k <= 0.
    """
    if not relevant or k <= 0:
        return 0.0
    rel = set(relevant)
    hits = sum(1 for cid in retrieved[:k] if cid in rel)
    return hits / len(rel)


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    """``1/rank`` of the first relevant item in ``retrieved`` (1-indexed), else 0."""
    rel = set(relevant)
    for rank, cid in enumerate(retrieved, start=1):
        if cid in rel:
            return 1.0 / rank
    return 0.0


def ndcg(retrieved: list[str], relevant: list[str], k: int | None = None) -> float:
    """Normalized Discounted Cumulative Gain with binary relevance.

    ``DCG@k  = Σ_{i=1..k} rel_i / log2(i + 1)`` where ``rel_i`` is 1 if the i-th
    retrieved item is relevant, else 0. ``iDCG@k`` is the DCG of the ideal
    ordering (all relevant items first). ``NDCG = DCG / iDCG`` (0 if iDCG is 0).
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    cutoff = k if k is not None else len(retrieved)
    if cutoff <= 0:
        return 0.0

    dcg = sum(
        (1.0 if retrieved[i] in rel else 0.0) / math.log2(i + 2)
        for i in range(min(cutoff, len(retrieved)))
    )
    # Ideal: as many relevant items as fit in the cutoff, ranked first.
    ideal_n = min(cutoff, len(rel))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def answer_exactness(predicted: str, expected: str) -> float:
    """Token-overlap (F1) between predicted and expected answers.

    A cheap, deterministic proxy for answer correctness; the LLM-as-judge
    handles semantic correctness in the on-demand eval. Returns 0.0 when either
    side has no tokens.
    """
    pred = Counter(_tokenize(predicted))
    exp = Counter(_tokenize(expected))
    if not pred or not exp:
        return 0.0
    overlap = sum((pred & exp).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(exp.values())
    return 2 * precision * recall / (precision + recall)


def aggregate_retrieval(results: list[tuple[list[str], list[str]]], k: int) -> RetrievalMetrics:
    """Aggregate per-query ``(retrieved, relevant)`` pairs into mean metrics.

    Each metric is averaged over the supplied pairs (a pair with no relevant
    items contributes 0 to recall/NDCG/MRR). ``n_questions`` is the pair count.
    """
    n = len(results)
    if n == 0:
        return RetrievalMetrics(recall_at_k=0.0, mrr=0.0, ndcg=0.0, n_questions=0)
    recall = sum(recall_at_k(r, rel, k) for r, rel in results) / n
    mrr = sum(reciprocal_rank(r, rel) for r, rel in results) / n
    nd = sum(ndcg(r, rel, k) for r, rel in results) / n
    return RetrievalMetrics(recall_at_k=recall, mrr=mrr, ndcg=nd, n_questions=n)


__all__ = [
    "RetrievalMetrics",
    "aggregate_retrieval",
    "answer_exactness",
    "ndcg",
    "recall_at_k",
    "reciprocal_rank",
]
