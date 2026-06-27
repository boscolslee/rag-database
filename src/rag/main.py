"""FastAPI application factory and ASGI entrypoint.

Run locally with::

    make dev
    # equivalently:
    uvicorn rag.main:app --reload

The app is built via :func:`create_app` so tests can construct an isolated
instance with overridden dependencies.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version as _pkg_version
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from rag.api.limiter import limiter
from rag.api.routes import demo, documents, feedback, health, query
from rag.config import settings
from rag.core.compat import ensure_compat_event_loop
from rag.core.exceptions import RagError
from rag.core.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown hooks.

    Startup: ensure a psycopg-compatible event loop, configure logging, and
    eager-init the DB engine so misconfiguration fails fast at boot.
    Shutdown: dispose the engine.
    """
    ensure_compat_event_loop()
    configure_logging()
    log = get_logger("rag.startup")
    log.info("startup", environment=settings.environment.value, app=settings.app_name)

    # Eagerly import so misconfiguration fails fast at boot, not first request.
    # Real client construction lives in each module's factory.
    yield

    from rag.db.session import dispose_engine

    await dispose_engine()
    log.info("shutdown")


def create_app() -> FastAPI:
    """Application factory — the single source of truth for app config."""
    app = FastAPI(
        title="Production-Grade RAG System",
        description=(
            "Retrieval-Augmented Generation over mixed enterprise data, with "
            "hybrid retrieval, automated evaluation, and a user feedback loop."
        ),
        version=_pkg_version("rag-database"),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Rate limiting — disabled by default; enable via RATE_LIMIT_ENABLED=true.
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
    app.add_middleware(SlowAPIMiddleware)

    _register_exception_handlers(app)
    _register_routes(app)

    return app


def _register_exception_handlers(app: FastAPI) -> None:
    """Map domain exceptions to a uniform JSON error envelope."""

    @app.exception_handler(RagError)
    async def handle_rag_error(request: Request, exc: RagError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )


def _register_routes(app: FastAPI) -> None:
    """Mount all route modules under a versioned prefix."""
    api = app
    api.include_router(health.router, tags=["health"])
    api.include_router(documents.router, prefix="/documents", tags=["documents"])
    api.include_router(query.router, prefix="/query", tags=["query"])
    api.include_router(feedback.router, prefix="/feedback", tags=["feedback"])
    api.include_router(demo.router, tags=["demo"])

    # Demo UI — a single self-contained page. Mounted last so it never shadows
    # the API routes above. (Only matches the exact "/" path.)
    index = Path(__file__).parent / "api" / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    async def demo_ui() -> FileResponse:
        return FileResponse(index)


# ASGI app — uvicorn imports this attribute directly.
app = create_app()
