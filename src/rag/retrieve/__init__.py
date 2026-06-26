"""Retrieval layer: pgvector hybrid store, ACL SQL filters, optional reranker."""

from __future__ import annotations

from rag.retrieve.filters import acl_overlap_sql, caller_acl_tags, is_admin
from rag.retrieve.reranker import Reranker
from rag.retrieve.store import PgVectorStore, SearchHit


def get_store() -> PgVectorStore:
    """Return a stateless pgvector store instance (sessions passed per-call)."""
    return PgVectorStore()


__all__ = [
    "PgVectorStore",
    "SearchHit",
    "Reranker",
    "acl_overlap_sql",
    "caller_acl_tags",
    "is_admin",
    "get_store",
]
