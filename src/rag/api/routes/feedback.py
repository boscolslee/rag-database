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

router = APIRouter()


@router.post("", response_model=FeedbackResponse, status_code=201)
async def create_feedback(
    payload: FeedbackCreate,
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> FeedbackResponse:
    """Record explicit feedback against a prior query.

    TODO(phase-feedback): persist (query_id, rating, comment, caller.user_id).
    The nightly feedback-mining task will later surface downvoted answers as
    candidate golden-set items.
    """
    raise NotImplementedError("Phase 4: persist feedback row")


@router.get("/mine", response_model=list[FeedbackResponse])
async def list_my_feedback(
    db: AsyncSession = DBSession,
    caller: Caller = CurrentCaller,
) -> list[FeedbackResponse]:
    """List feedback submitted by the current caller."""
    raise NotImplementedError("Phase 4: select feedback by user_id")
