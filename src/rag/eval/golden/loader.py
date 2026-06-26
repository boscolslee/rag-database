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

from dataclasses import dataclass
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
    expected_chunk_ids: list[str]
    tags: list[str]


def load_golden(path: str | Path | None = None) -> list[GoldenItem]:
    """Load and validate the golden dataset from a JSONL file.

    TODO(phase-eval): implement file read + validation. Skip malformed items
    with a warning. Raise if the file is missing AND no path override given.
    """
    p = Path(path or settings.eval_golden_path)
    log.info("golden.load", path=str(p))
    if not p.exists():
        log.warning("golden.missing", path=str(p))
        return []
    raise NotImplementedError("Phase 3: parse JSONL → GoldenItem list")
