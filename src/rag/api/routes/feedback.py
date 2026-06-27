"""Feedback endpoints — the user feedback loop.

POST /feedback       — record a 👍/👎 (+ optional comment) against a query.
GET  /feedback/mine  — list the caller's feedback (for analytics/debugging).
"""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession

from rag.api.schemas import FeedbackCreate, FeedbackResponse
from rag.core.security import Caller
from rag.deps import CurrentCaller, DBSession
from rag.feedback import get_user_feedback, submit_feedback

router = APIRouter()


@router.post("", response_model=FeedbackResponse, status_code=201)
async def create_feedback(
    payload: FeedbackCreate,
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> FeedbackResponse:
    """Record explicit feedback against a prior query.

    The nightly feedback-mining task surfaces downvoted answers as candidate
    golden-set items.
    """
    row = await submit_feedback(
        db,
        query_id=payload.query_id,
        user_id=caller.user_id,
        rating=payload.rating.value,
        comment=payload.comment,
    )
    return FeedbackResponse.model_validate(row)


@router.get("/mine", response_model=list[FeedbackResponse])
async def list_my_feedback(
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> list[FeedbackResponse]:
    """List feedback submitted by the current caller."""
    rows = await get_user_feedback(db, caller.user_id)
    return [FeedbackResponse.model_validate(r) for r in rows]
