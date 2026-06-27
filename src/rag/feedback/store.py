"""Feedback persistence — write/query 👍👎 comments against queries.

Thin data-access layer over the ORM ``Feedback`` + ``Query`` models. Kept
separate from the service layer so the persistence API is mockable in tests.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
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
    """Persist a feedback row and return it with server-generated fields populated."""
    row = Feedback(
        query_id=query_id,
        user_id=user_id,
        rating=rating,
        comment=comment,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row


async def list_feedback_by_user(db: AsyncSession, user_id: str, limit: int = 50) -> list[Feedback]:
    """Return a user's feedback, newest first."""
    result = await db.execute(
        select(Feedback)
        .where(Feedback.user_id == user_id)
        .order_by(Feedback.created_at.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


async def list_downvoted_queries(db: AsyncSession, since_days: int = 7) -> list[Query]:
    """Return queries that received a 'down' rating within the window.

    Used by the nightly feedback-mining task to surface failure candidates for
    the golden set. Each query is returned at most once even if it received
    multiple downvotes.
    """
    since = datetime.now(UTC) - timedelta(days=since_days)
    result = await db.execute(
        select(Query)
        .join(Feedback, Feedback.query_id == Query.id)
        .where(Feedback.rating == "down", Feedback.created_at >= since)
        .order_by(Feedback.created_at.desc())
        .distinct()
    )
    return list(result.scalars().all())
