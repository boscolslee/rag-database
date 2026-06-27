"""Health & readiness endpoints.

``GET /health``       — liveness (process up).
``GET /health/ready`` — readiness (dependencies reachable: DB, Redis, Celery).

The readiness probe pings each dependency with a short timeout and reports per-
component status plus an aggregate. A failed component degrades the overall
status to ``degraded`` but still returns 200 so orchestrators can inspect the
breakdown; flip to 503 in production wiring once the gateway expects that.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter
from sqlalchemy import text

from rag.config import settings
from rag.db.session import get_engine

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe. Returns 200 as long as the process is alive."""
    return {"status": "ok", "app": settings.app_name}


async def _check_database() -> tuple[str, bool]:
    """Ping Postgres with ``SELECT 1`` over the shared async engine."""
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return "ok", True
    except Exception as exc:
        return f"error: {type(exc).__name__}", False


async def _check_redis() -> tuple[str, bool]:
    """Ping Redis via the async client; degrade gracefully if unreachable."""
    try:
        import redis.asyncio as redis
        from redis.asyncio import Redis

        client: Redis = redis.from_url(settings.redis_url)  # type: ignore[no-untyped-call]
        try:
            await client.ping()
        finally:
            await client.aclose()
        return "ok", True
    except Exception as exc:
        return f"error: {type(exc).__name__}", False


async def _check_celery(timeout: float = 3.0) -> tuple[str, bool]:
    """Ping Celery workers via the broker; degrade if no workers respond."""
    try:
        from rag.workers.celery_app import app as celery_app

        # control.ping() returns a list of responding workers (or []).
        # It is a blocking call, so wrap it in a thread with a timeout.
        loop = asyncio.get_running_loop()
        workers = await asyncio.wait_for(
            loop.run_in_executor(None, celery_app.control.ping, timeout),
            timeout=timeout + 1.0,
        )
        if workers:
            return f"ok ({len(workers)} worker(s))", True
        return "no workers responding", False
    except TimeoutError:
        return "timeout", False
    except Exception as exc:
        return f"error: {type(exc).__name__}", False


@router.get("/health/ready")
async def ready() -> dict[str, object]:
    """Readiness probe — checks DB, Redis, and Celery connectivity in parallel."""
    results = await asyncio.gather(
        _check_database(),
        _check_redis(),
        _check_celery(),
    )
    (db_status, db_ok), (redis_status, redis_ok), (celery_status, celery_ok) = results

    checks = {
        "database": db_status,
        "redis": redis_status,
        "celery": celery_status,
    }
    all_ok = db_ok and redis_ok and celery_ok
    return {
        "status": "ok" if all_ok else "degraded",
        "checks": checks,
    }
