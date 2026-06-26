"""Unit tests for the golden-dataset loader."""

from __future__ import annotations

import json

import pytest

from rag.eval.golden import load_golden

pytestmark = pytest.mark.unit


def _write(path, items: list[dict]) -> str:
    lines = [json.dumps(it) for it in items]
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_loads_valid_items(tmp_path) -> None:
    f = _write(
        tmp_path / "golden.jsonl",
        [
            {
                "id": "q1",
                "question": "How much leave?",
                "expected_answer": "20 days",
                "expected_chunk_ids": ["c1"],
                "tags": ["hr"],
            },
            {
                "id": "q2",
                "question": "Remote policy?",
                "expected_chunk_ids": ["c2"],
            },
        ],
    )
    items = load_golden(f)
    assert [i.id for i in items] == ["q1", "q2"]
    assert items[0].expected_answer == "20 days"
    assert items[1].expected_answer is None
    assert items[1].expected_chunk_ids == ["c2"]


def test_skips_malformed_lines(tmp_path, caplog) -> None:
    f = tmp_path / "golden.jsonl"
    f.write_text(
        json.dumps({"id": "q1", "question": "ok", "expected_chunk_ids": ["c1"]})
        + "\nnot json\n"
        + json.dumps({"id": "q2", "question": "ok2", "expected_chunk_ids": ["c2"]})
        + "\n",
        encoding="utf-8",
    )
    items = load_golden(str(f))
    assert [i.id for i in items] == ["q1", "q2"]  # malformed middle line skipped


def test_skips_item_with_neither_answer_nor_chunks(tmp_path) -> None:
    f = _write(
        tmp_path / "golden.jsonl",
        [{"id": "q1", "question": "useless"}],  # no expected_* fields
    )
    items = load_golden(str(f))
    assert items == []


def test_missing_file_returns_empty(tmp_path) -> None:
    assert load_golden(str(tmp_path / "nope.jsonl")) == []


def test_rejects_non_string_chunk_ids(tmp_path) -> None:
    f = _write(
        tmp_path / "golden.jsonl",
        [{"id": "q1", "question": "q", "expected_chunk_ids": [123]}],
    )
    assert load_golden(str(f)) == []
