"""Feedback-mining Celery task — nightly loop closure.

Surfaces downvoted queries as candidate golden-set items. This is the
"feedback → eval" half of the feedback loop: real user pain becomes measurable
regression coverage. A human reviews candidates before they enter the golden set.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from celery import shared_task

from rag.core.logging import get_logger
from rag.db.session import get_session_factory
from rag.feedback.store import list_downvoted_queries

log = get_logger("rag.feedback.tasks")

_CANDIDATES_PATH = Path("data/eval/golden/candidates.jsonl")


@shared_task(name="rag.feedback.mine_candidates")  # type: ignore[untyped-decorator]  # celery @shared_task is untyped
def mine_candidates() -> int:
    """Find recent downvoted queries and write them as golden candidates.

    1. Query feedback.store.list_downvoted_queries(since_days=7).
    2. For each: build a candidate GoldenItem (question + retrieved chunks
       as expected_chunk_ids; leave expected_answer empty for review).
    3. Append to data/eval/golden/candidates.jsonl for human review.
    4. Return the count mined.
    """
    import asyncio

    return asyncio.run(_mine_candidates_async())


async def _mine_candidates_async() -> int:
    """Async body of the mining task (runs inside asyncio.run)."""
    log.info("feedback.mine.start")

    session_factory = get_session_factory()
    async with session_factory() as db:
        queries = await list_downvoted_queries(db, since_days=7)

    if not queries:
        log.info("feedback.mine.none")
        return 0

    # Build candidate golden items from downvoted queries.
    now_iso = datetime.now(UTC).isoformat()
    candidates: list[dict[str, object]] = []
    for i, q in enumerate(queries, start=1):
        chunk_ids = [h.get("chunk_id", "") for h in q.retrieved if isinstance(h, dict)]
        candidate: dict[str, object] = {
            "id": f"candidate-{now_iso[:10]}-{i:03d}",
            "question": q.question,
            "expected_answer": None,  # human review required
            "expected_chunk_ids": chunk_ids,
            "tags": ["candidate", "mined-from-feedback"],
        }
        candidates.append(candidate)

    # Append to candidates file (atomic within a single write, but append so
    # previous runs' candidates are preserved for review).
    _CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(c, ensure_ascii=False) for c in candidates) + "\n"
    with open(_CANDIDATES_PATH, "a", encoding="utf-8") as f:
        f.write(lines)

    log.info("feedback.mine.done", count=len(candidates), path=str(_CANDIDATES_PATH))
    return len(candidates)
