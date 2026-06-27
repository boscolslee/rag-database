"""Unit tests for feedback.service — business logic."""

from __future__ import annotations

from uuid import uuid4

import pytest

from rag.core.exceptions import NotFoundError, ValidationError

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fake store + DB
# ---------------------------------------------------------------------------
class _FakeFeedback:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


class _FakeStore:
    """Simulates the store layer (memory-backed)."""

    def __init__(self) -> None:
        self.feedback: list[_FakeFeedback] = []
        self._queries: dict[str, _FakeFeedback] = {}

    def register_query(self, qid: str) -> None:
        self._queries[qid] = _FakeFeedback(id=qid)

    async def create(self, db, *, query_id, user_id, rating, comment):
        row = _FakeFeedback(query_id=query_id, user_id=user_id, rating=rating, comment=comment)
        self.feedback.append(row)
        return row

    async def list_by_user(self, db, user_id, limit=50):
        return [f for f in self.feedback if f.user_id == user_id][:limit]


class _FakeDB:
    """Simulates AsyncSession.get() for query existence check."""

    def __init__(self, store: _FakeStore) -> None:
        self._store = store

    async def get(self, model, ident):
        return self._store._queries.get(str(ident))


# ---------------------------------------------------------------------------
# submit_feedback
# ---------------------------------------------------------------------------
async def test_submit_feedback_rejects_invalid_rating(monkeypatch) -> None:
    from rag.feedback import service

    store = _FakeStore()
    db = _FakeDB(store)
    monkeypatch.setattr(service, "_create", store.create)

    with pytest.raises(ValidationError, match="Invalid rating"):
        await service.submit_feedback(db, query_id=uuid4(), user_id="alice", rating="bad", comment=None)


async def test_submit_feedback_rejects_missing_query(monkeypatch) -> None:
    from rag.feedback import service

    store = _FakeStore()
    db = _FakeDB(store)
    monkeypatch.setattr(service, "_create", store.create)

    with pytest.raises(NotFoundError, match="Query"):
        await service.submit_feedback(db, query_id=uuid4(), user_id="alice", rating="up", comment=None)


async def test_submit_feedback_persists_and_returns(monkeypatch) -> None:
    from rag.feedback import service

    store = _FakeStore()
    qid = uuid4()
    store.register_query(str(qid))
    db = _FakeDB(store)
    monkeypatch.setattr(service, "_create", store.create)

    row = await service.submit_feedback(db, query_id=qid, user_id="bob", rating="down", comment="bad")
    assert row.rating == "down"
    assert row.user_id == "bob"
    assert row.comment == "bad"
    assert len(store.feedback) == 1


# ---------------------------------------------------------------------------
# get_user_feedback
# ---------------------------------------------------------------------------
async def test_get_user_feedback_returns_users_feedback(monkeypatch) -> None:
    from rag.feedback import service

    store = _FakeStore()
    db = _FakeDB(store)
    monkeypatch.setattr(service, "list_feedback_by_user", store.list_by_user)

    store.feedback = [
        _FakeFeedback(user_id="alice", rating="up"),
        _FakeFeedback(user_id="bob", rating="down"),
        _FakeFeedback(user_id="alice", rating="down"),
    ]

    results = await service.get_user_feedback(db, "alice")
    assert len(results) == 2
    assert all(r.user_id == "alice" for r in results)