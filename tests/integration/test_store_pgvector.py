"""Integration test: pgvector store against a live Postgres+pgvector.

Requires `make docker-up` + `make migrate`. Verifies the full hybrid-search
contract: upsert → dense+BM25 retrieval → ACL filtering → delete.
"""

from __future__ import annotations

import asyncio
import sys
from uuid import uuid4

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _run(coro):
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(coro)


def test_upsert_hybrid_search_and_delete() -> None:
    from rag.config import settings
    from rag.core.security import Caller
    from rag.db.models import Chunk as ChunkModel
    from rag.db.models import Document
    from rag.db.session import dispose_engine, get_session_factory
    from rag.retrieve.store import PgVectorStore

    dim = settings.embedding_dimension

    def vec(i: int) -> list[float]:
        v = [0.0] * dim
        v[i] = 1.0
        return v

    async def scenario() -> None:
        factory = get_session_factory()
        doc_id = uuid4()
        other_id = uuid4()
        doc = Document(
            id=doc_id,
            source_uri="hr.md",
            document_type="markdown",
            owner_group="hr",
            acl_tags=["hr"],
            status="succeeded",
        )
        other = Document(
            id=other_id,
            source_uri="secret.md",
            document_type="markdown",
            owner_group="legal",
            acl_tags=["legal"],
            status="succeeded",
        )
        store = PgVectorStore()
        async with factory() as db:
            db.add(doc)
            db.add(other)
            await db.flush()
            await store.upsert(
                db,
                [
                    ChunkModel(
                        id=uuid4(),
                        document_id=doc_id,
                        ordinal=0,
                        text="Employees receive 20 days of paid leave per year.",
                        token_count=10,
                        hash="h1",
                        embedding=vec(0),
                    ),
                    ChunkModel(
                        id=uuid4(),
                        document_id=other_id,
                        ordinal=0,
                        text="Confidential legal settlement details.",
                        token_count=6,
                        hash="h2",
                        embedding=vec(1),
                    ),
                ],
            )
            await db.commit()

        # HR caller: sees the leave chunk, never the legal one.
        caller = Caller(user_id="alice", acl_tags=("hr",))
        async with factory() as db:
            hits = await store.hybrid_search(
                db,
                query_vector=vec(0),
                query_text="how much paid leave",
                caller=caller,
                top_k=5,
            )
        texts = " ".join(h.text for h in hits)
        assert "paid leave" in texts
        assert "Confidential" not in texts  # ACL enforced

        # Admin caller: can see the legal chunk.
        admin = Caller(user_id="root", acl_tags=("all",))
        async with factory() as db:
            admin_hits = await store.hybrid_search(
                db,
                query_vector=vec(1),
                query_text="legal settlement",
                caller=admin,
                top_k=5,
            )
        assert any("Confidential" in h.text for h in admin_hits)

        # Cleanup.
        from sqlalchemy import delete as sa_delete

        async with factory() as db:
            await store.delete_by_document(db, str(doc_id))
            await store.delete_by_document(db, str(other_id))
            await db.execute(sa_delete(Document).where(Document.id.in_([doc_id, other_id])))
            await db.commit()

    try:
        _run(scenario())
    finally:
        _run(dispose_engine())
