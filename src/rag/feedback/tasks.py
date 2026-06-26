"""Feedback-mining Celery task — nightly loop closure.

Surfaces downvoted queries as candidate golden-set items. This is the
"feedback → eval" half of the feedback loop: real user pain becomes measurable
regression coverage. A human reviews candidates before they enter the golden set.
"""

from __future__ import annotations

from celery import shared_task

from rag.core.logging import get_logger

log = get_logger("rag.feedback.tasks")


@shared_task(name="rag.feedback.mine_candidates")  # type: ignore[untyped-decorator]  # celery @shared_task is untyped
def mine_candidates() -> int:
    """Find recent downvoted queries and write them as golden candidates.

    TODO(phase-feedback):
        1. Query feedback.store.list_downvoted_queries(since_days=7).
        2. For each: build a candidate GoldenItem (question + retrieved chunks
           as expected_chunk_ids; leave expected_answer empty for review).
        3. Append to data/eval/golden/candidates.jsonl for human review.
        4. Return the count mined.
    """
    log.info("feedback.mine.start")
    raise NotImplementedError("Phase 4: mine downvoted queries → golden candidates")
