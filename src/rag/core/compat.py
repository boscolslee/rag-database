"""Platform compatibility shims.

psycopg's async mode is incompatible with Windows' default ProactorEventLoop,
so on win32 we force the SelectorEventLoop — which psycopg, uvicorn, and
pytest-asyncio all work with. Call :func:`ensure_compat_event_loop` from any
process that uses the async engine (the FastAPI app lifespan, the Celery
worker, and integration tests).
"""

from __future__ import annotations

import asyncio
import sys


def ensure_compat_event_loop() -> None:
    """On Windows, switch to the SelectorEventLoop for psycopg compatibility."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
