"""Feedback persistence — write/query 👍👎 comments against queries.

Thin data-access layer over the ORM ``Feedback`` + ``Query`` models. Kept
separate from the service layer so the persistence API is mockable in tests.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from rag.db.models import Feedback, Query


async def create_feedback(
    db: AsyncSession,
    *,
    query_id: UUID,
    user_id: str,
    rating: str,
    comment: str | None,
) -> Feedback:
    """Persist a feedback row.

    TODO(phase-feedback): validate the query exists and belongs to the user
    (or is at least visible to them), then insert.
    """
    raise NotImplementedError("Phase 4: insert feedback row")


async def list_feedback_by_user(db: AsyncSession, user_id: str, limit: int = 50) -> list[Feedback]:
    """Return a user's feedback, newest first."""
    raise NotImplementedError("Phase 4: select feedback by user_id")


async def list_downvoted_queries(db: AsyncSession, since_days: int = 7) -> list[Query]:
    """Return queries that received a 'down' rating within the window.

    Used by the nightly feedback-mining task to surface failure candidates for
    the golden set.
    """
    raise NotImplementedError("Phase 4: join feedback+queries, filter rating='down'")
