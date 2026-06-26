"""Structured logging via structlog.

Produces JSON logs in staging/production and pretty console logs in local dev.
Every log line carries a request id and the app name so traces are greppable.
"""

from __future__ import annotations

import logging
import sys

import structlog

from rag.config import settings


def configure_logging() -> None:
    """Configure root + structlog logging. Call once at app startup."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Foreign libs (uvicorn, sqlalchemy) → stdlib logging; structlog wraps it.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if settings.is_local:
        renderer: structlog.types.Processor = structlog.dev.ConsoleRenderer(colors=True)
    else:
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound structured logger."""
    return structlog.get_logger(name)  # type: ignore[no-any-return]
