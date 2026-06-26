"""FastAPI dependency providers (dependency injection).

Routes depend on these callables rather than constructing services directly,
which keeps them thin and makes the whole request graph testable — tests can
override any provider via ``app.dependency_overrides``.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from rag.core.security import Caller, get_caller
from rag.db.session import get_session


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    """Yield an async DB session scoped to the request and close it after.

    Delegates to :func:`rag.db.session.get_session`, driving the underlying
    async generator to completion so its ``async with`` block (which owns the
    session) is entered *and* exited cleanly. ``request`` is accepted so FastAPI
    can bind this as a dependency and so request-scoped context (e.g. a request
    id) can be attached later; tests override via ``dependency_overrides``.
    """
    # Drive the generator ourselves: ``anext`` enters the ``async with`` and
    # yields the session; ``aclose`` exits it, which closes the session exactly
    # once — avoiding the prior double-close / unbalanced-generator bug.
    session_gen = get_session()
    session = await anext(session_gen)
    try:
        yield session
    finally:
        await session_gen.aclose()


def caller() -> Caller:
    """Resolve the authenticated caller for the current request."""
    return get_caller()


# Common dependency shortcuts used across routes.
DBSession = Depends(get_db)
CurrentCaller = Depends(caller)
