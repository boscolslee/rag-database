"""Unit tests for the deterministic eval metrics (pure functions)."""

from __future__ import annotations

import pytest

from rag.eval.metrics import (
    aggregate_retrieval,
    answer_exactness,
    ndcg,
    recall_at_k,
    reciprocal_rank,
)

pytestmark = pytest.mark.unit


# ── recall@k ──


def test_recall_perfect_when_all_relevant_in_topk() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "b"], k=3) == 1.0


def test_recall_partial() -> None:
    # relevant {b,d}; only b in top-2 → 1/2
    assert recall_at_k(["a", "b", "c"], ["b", "d"], k=2) == 0.5
    assert recall_at_k(["a", "b", "c"], ["b", "d"], k=3) == 0.5  # still only b retrieved


def test_recall_zero_when_no_overlap() -> None:
    assert recall_at_k(["a", "b"], ["c", "d"], k=2) == 0.0


def test_recall_zero_when_no_relevant_or_bad_k() -> None:
    assert recall_at_k(["a", "b"], [], k=2) == 0.0
    assert recall_at_k(["a", "b"], ["a"], k=0) == 0.0


# ── reciprocal rank ──


def test_reciprocal_rank_first_position() -> None:
    assert reciprocal_rank(["a", "b"], ["a"]) == 1.0


def test_reciprocal_rank_second_position() -> None:
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == 0.5


def test_reciprocal_rank_absent() -> None:
    assert reciprocal_rank(["a", "b"], ["c"]) == 0.0


# ── NDCG ──


def test_ndcg_perfect_when_relevant_first() -> None:
    assert ndcg(["a", "b", "c"], ["a"]) == pytest.approx(1.0)


def test_ndcg_degrades_with_rank() -> None:
    # relevant at pos 2 → DCG = 1/log2(3), iDCG = 1/log2(2) = 1 → ~0.6309
    assert ndcg(["a", "b", "c"], ["b"]) == pytest.approx(1.0 / 1.5849625, abs=1e-6)


def test_ndcg_two_relevant_ideal_order() -> None:
    assert ndcg(["a", "b", "c"], ["a", "b"]) == pytest.approx(1.0)


def test_ndcg_two_relevant_swapped() -> None:
    # retrieved [b,a]; relevant {a,b} → DCG = 1/log2(2) + 1/log2(3); iDCG same → 1.0
    assert ndcg(["b", "a", "c"], ["a", "b"]) == pytest.approx(1.0)


def test_ndcg_zero_when_no_relevant() -> None:
    assert ndcg(["a", "b"], []) == 0.0


# ── answer exactness (token-F1) ──


def test_answer_exactness_identical() -> None:
    assert answer_exactness("20 days of paid leave", "20 days of paid leave") == 1.0


def test_answer_exactness_no_overlap() -> None:
    assert answer_exactness("the quick brown fox", "lazy dog sleeps") == 0.0


def test_answer_exactness_empty() -> None:
    assert answer_exactness("", "an answer") == 0.0
    assert answer_exactness("an answer", "") == 0.0


def test_answer_exactness_partial() -> None:
    # pred {the,cat,sat} exp {the,cat}: overlap 2, P=2/3 R=1 → F1=0.8
    assert answer_exactness("the cat sat", "the cat") == pytest.approx(0.8)


def test_answer_exactness_case_insensitive() -> None:
    assert answer_exactness("Paid Leave", "paid leave") == 1.0


# ── aggregate ──


def test_aggregate_means_across_pairs() -> None:
    # pair1: perfect recall (a in top1); pair2: zero recall
    results = [(["a"], ["a"]), (["a"], ["b"])]
    m = aggregate_retrieval(results, k=1)
    assert m.n_questions == 2
    assert m.recall_at_k == 0.5  # (1.0 + 0.0) / 2
    assert m.mrr == 0.5  # (1.0 + 0.0) / 2


def test_aggregate_empty() -> None:
    m = aggregate_retrieval([], k=5)
    assert m.n_questions == 0
    assert m.recall_at_k == 0.0
