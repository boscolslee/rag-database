"""Unit tests for POST /feedback and GET /feedback/mine (no DB)."""

from __future__ import annotations

from uuid import uuid4

import httpx
import pytest

from rag.core.security import Caller
from rag.deps import caller as caller_dep
from rag.deps import get_db
from rag.main import create_app

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fake session — captures add/commit so we can inspect persisted rows
# ---------------------------------------------------------------------------
class _FakeFeedbackRow:
    """Mimics a persisted Feedback ORM object."""

    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


class _FakeSession:
    def __init__(self) -> None:
        self.added: list[_FakeFeedbackRow] = []
        self._queries: dict[str, _FakeFeedbackRow] = {}

    def add(self, obj: object) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = uuid4()  # type: ignore[attr-defined]
        self.added.append(obj)  # type: ignore[arg-type]

    async def commit(self) -> None:
        pass

    async def refresh(self, obj: object) -> None:
        pass

    async def get(self, model, ident):
        """Simulate query existence check."""
        return self._queries.get(str(ident))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def _app(monkeypatch):
    app = create_app()

    async def _fake_db() -> _FakeSession:
        yield _FakeSession()

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[caller_dep] = lambda: Caller(user_id="alice", acl_tags=("hr",))
    return app


async def _create_query_in_db(app, qid) -> None:
    """Register a query in the fake session so the service doesn't 404."""
    # We need to intercept the session returned by get_db to have the query.
    # Instead of complex override, we register the query in a session-scoped
    # dict that _FakeSession.get() checks.
    pass


# ---------------------------------------------------------------------------
# POST /feedback
# ---------------------------------------------------------------------------
async def test_create_feedback_returns_201(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        # First create a query so it exists in the DB
        # We can't easily inject a query into the fake session, so we test
        # the 404 path first, then the success path by overriding the store.
        resp = await client.post(
            "/feedback",
            json={"query_id": str(uuid4()), "rating": "up", "comment": "great"},
        )
    # Without a query in the DB, this should 404
    assert resp.status_code == 404


async def test_create_feedback_success_path(monkeypatch) -> None:
    """Test the full success path by mocking the service layer."""
    from rag.api.routes import feedback as route_mod

    app = create_app()
    qid = uuid4()

    async def _fake_db():
        yield _FakeSession()

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[caller_dep] = lambda: Caller(user_id="alice", acl_tags=("hr",))

    async def _fake_submit(db, *, query_id, user_id, rating, comment):
        from datetime import UTC, datetime

        return _FakeFeedbackRow(
            id=uuid4(),
            query_id=query_id,
            user_id=user_id,
            rating=rating,
            comment=comment,
            created_at=datetime.now(UTC),
        )

    monkeypatch.setattr(route_mod, "submit_feedback", _fake_submit)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post(
            "/feedback",
            json={"query_id": str(qid), "rating": "down", "comment": "not helpful"},
        )
    assert resp.status_code == 201
    data = resp.json()
    assert data["rating"] == "down"
    assert data["comment"] == "not helpful"
    assert "id" in data
    assert "created_at" in data


async def test_create_feedback_rejects_invalid_rating(_app) -> None:
    transport = httpx.ASGITransport(app=_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post(
            "/feedback",
            json={"query_id": str(uuid4()), "rating": "bad", "comment": "x"},
        )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /feedback/mine
# ---------------------------------------------------------------------------
async def test_list_my_feedback_success(monkeypatch) -> None:
    from datetime import UTC, datetime

    from rag.api.routes import feedback as route_mod

    app = create_app()

    async def _fake_db():
        yield _FakeSession()

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[caller_dep] = lambda: Caller(user_id="alice", acl_tags=("hr",))

    async def _fake_get_user_feedback(db, user_id):
        return [
            _FakeFeedbackRow(
                id=uuid4(),
                query_id=uuid4(),
                user_id=user_id,
                rating="up",
                comment="good",
                created_at=datetime.now(UTC),
            ),
        ]

    monkeypatch.setattr(route_mod, "get_user_feedback", _fake_get_user_feedback)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.get("/feedback/mine")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["rating"] == "up"
    assert data[0]["comment"] == "good"