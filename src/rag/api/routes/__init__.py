"""Route module index. Each route module exports an ``APIRouter`` named ``router``."""

from rag.api.routes import documents, feedback, health, query

__all__ = ["documents", "feedback", "health", "query"]
