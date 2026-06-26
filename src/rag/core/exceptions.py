"""Domain-specific exception hierarchy.

FastAPI exception handlers (registered in :mod:`rag.main`) map these to
consistent JSON error envelopes so the API has a uniform error contract.
"""

from __future__ import annotations


class RagError(Exception):
    """Base class for all RAG domain errors."""

    status_code: int = 500
    code: str = "rag_error"

    def __init__(self, message: str = "", *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class NotFoundError(RagError):
    status_code = 404
    code = "not_found"


class AccessDeniedError(RagError):
    status_code = 403
    code = "access_denied"


class ValidationError(RagError):
    status_code = 422
    code = "validation_error"


class IngestionError(RagError):
    """Raised when a document fails to parse/chunk/embed/upsert."""

    status_code = 422
    code = "ingestion_failed"


class RetrievalError(RagError):
    status_code = 502
    code = "retrieval_failed"


class LLMError(RagError):
    status_code = 502
    code = "llm_failed"


class EmbeddingError(RagError):
    status_code = 502
    code = "embedding_failed"


class ConfigurationError(RagError):
    status_code = 500
    code = "configuration_error"
