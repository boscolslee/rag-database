"""Core cross-cutting concerns: config, logging, exceptions, security."""

from rag.core.exceptions import (
    AccessDeniedError,
    ConfigurationError,
    EmbeddingError,
    IngestionError,
    LLMError,
    NotFoundError,
    RagError,
    RetrievalError,
    ValidationError,
)
from rag.core.logging import configure_logging, get_logger
from rag.core.security import Caller, dev_caller, get_caller

__all__ = [
    "Caller",
    "AccessDeniedError",
    "ConfigurationError",
    "EmbeddingError",
    "IngestionError",
    "LLMError",
    "NotFoundError",
    "RagError",
    "RetrievalError",
    "ValidationError",
    "configure_logging",
    "dev_caller",
    "get_caller",
    "get_logger",
]
