"""Rate-limiting singleton for FastAPI routes.

Creates a module-level :class:`slowapi.Limiter` that is also attached to
``app.state.limiter`` in :func:`rag.main.create_app`. Route modules import
``limiter`` from here — decorators are no-ops when ``RATE_LIMIT_ENABLED=false``
(the default for local dev).
"""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

from rag.config import settings

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[settings.rate_limit_default] if settings.rate_limit_enabled else [],
    enabled=settings.rate_limit_enabled,
)
