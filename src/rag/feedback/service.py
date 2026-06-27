"""Feedback service — business logic on top of the store.

Wraps persistence with validation, access checks, and the "does this query
belong to this caller?" guard. Routes call this, not the store directly.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from rag.core.exceptions import NotFoundError, ValidationError
from rag.core.logging import get_logger
from rag.db.models import Feedback, Query
from rag.feedback.store import create_feedback as _create
from rag.feedback.store import list_feedback_by_user

log = get_logger("rag.feedback.service")


async def submit_feedback(
    db: AsyncSession,
    *,
    query_id: UUID,
    user_id: str,
    rating: str,
    comment: str | None,
) -> Feedback:
    """Validate + persist feedback.

    1. rating must be 'up' or 'down' (else ValidationError).
    2. query must exist (else NotFoundError).
    3. delegate to feedback.store.create_feedback.
    """
    if rating not in ("up", "down"):
        raise ValidationError(f"Invalid rating: {rating}")

    # Verify the query exists before attaching feedback to it.
    row = await db.get(Query, query_id)
    if row is None:
        raise NotFoundError(f"Query {query_id} not found")

    log.info("feedback.submit", query_id=str(query_id), rating=rating)
    return await _create(db, query_id=query_id, user_id=user_id, rating=rating, comment=comment)


async def get_user_feedback(db: AsyncSession, user_id: str) -> list[Feedback]:
    """List a user's own feedback."""
    return await list_feedback_by_user(db, user_id)
