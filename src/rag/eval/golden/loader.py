"""Golden dataset — curated Q&A pairs for CI-gated regression eval.

Schema (one JSON object per line — JSONL):

    {
      "id": "q001",
      "question": "What is our remote work policy?",
      "expected_answer": "Employees may work remotely up to 3 days/week...",
      "expected_chunk_ids": ["uuid-1", "uuid-2"],   # for retrieval metrics
      "tags": ["policy", "hr"]
    }

``expected_answer`` enables answer-exactness/faithfulness metrics;
``expected_chunk_ids`` enables recall@k / MRR / NDCG. Both are optional but a
golden item without EITHER is useless — the loader warns and skips it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from rag.config import settings
from rag.core.logging import get_logger

log = get_logger("rag.eval.golden")


@dataclass(frozen=True)
class GoldenItem:
    """One curated Q&A item."""

    id: str
    question: str
    expected_answer: str | None
    expected_chunk_ids: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


def load_golden(path: str | Path | None = None) -> list[GoldenItem]:
    """Load and validate the golden dataset from a JSONL file.

    Malformed lines (bad JSON, missing id/question, or no expected_answer AND no
    expected_chunk_ids) are skipped with a warning — one bad row must not fail
    the whole run. A missing file logs a warning and returns ``[]`` so the caller
    (the eval script) can decide how to surface that.
    """
    p = Path(path or settings.eval_golden_path)
    log.info("golden.load", path=str(p))
    if not p.exists():
        log.warning("golden.missing", path=str(p))
        return []

    items: list[GoldenItem] = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError("golden item is not a JSON object")
            item = _from_dict(obj)
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            log.warning("golden.skip_malformed", path=str(p), line=lineno, error=str(exc))
            continue
        items.append(item)
    log.info("golden.loaded", n=len(items), path=str(p))
    return items


def _from_dict(obj: dict[str, object]) -> GoldenItem:
    """Build a GoldenItem from a parsed JSON object, validating required fields."""
    gid = obj.get("id")
    question = obj.get("question")
    if not isinstance(gid, str) or not gid:
        raise ValueError("golden item missing string 'id'")
    if not isinstance(question, str) or not question:
        raise ValueError("golden item missing string 'question'")

    expected_answer = obj.get("expected_answer")
    if expected_answer is not None and not isinstance(expected_answer, str):
        raise ValueError("'expected_answer' must be a string")

    chunk_ids = obj.get("expected_chunk_ids", [])
    if not isinstance(chunk_ids, list) or not all(isinstance(c, str) for c in chunk_ids):
        raise ValueError("'expected_chunk_ids' must be a list of strings")

    tags = obj.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("'tags' must be a list of strings")

    # Useless without at least one of these — retrieval vs answer metric source.
    if not expected_answer and not chunk_ids:
        raise ValueError("golden item has neither expected_answer nor expected_chunk_ids")

    return GoldenItem(
        id=gid,
        question=question,
        expected_answer=expected_answer,
        expected_chunk_ids=list(chunk_ids),
        tags=list(tags),
    )


__all__ = ["GoldenItem", "load_golden"]
