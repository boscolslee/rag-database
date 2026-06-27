"""Unit tests for feedback.store — the data-access layer."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from rag.db.models import Feedback, Query

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fake async session that captures SQL operations
# ---------------------------------------------------------------------------
class _FakeSession:
    """Captures add/commit/refresh/execute for store-layer tests."""

    def __init__(self) -> None:
        self.added: list[object] = []
        self.committed = False
        self._execute_result: list[tuple[object, ...]] = []

    def add(self, obj: object) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = uuid4()  # type: ignore[attr-defined]
        self.added.append(obj)

    async def commit(self) -> None:
        self.committed = True

    async def refresh(self, obj: object) -> None:
        pass  # simulate server-generated defaults

    async def execute(self, _stmt: object) -> _FakeResult:
        return _FakeResult(self._execute_result)


class _FakeResult:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self._rows = rows

    def scalars(self) -> _FakeScalars:
        return _FakeScalars(self._rows)


class _FakeScalars:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[object]:
        return [r[0] for r in self._rows]


# ---------------------------------------------------------------------------
# create_feedback
# ---------------------------------------------------------------------------
async def test_create_feedback_persists_row() -> None:
    from rag.feedback.store import create_feedback

    db = _FakeSession()
    qid = uuid4()
    row = await create_feedback(db, query_id=qid, user_id="alice", rating="up", comment="nice")

    assert db.committed
    assert row in db.added
    assert row.rating == "up"
    assert row.user_id == "alice"
    assert row.query_id == qid
    assert row.comment == "nice"


# ---------------------------------------------------------------------------
# list_feedback_by_user
# ---------------------------------------------------------------------------
async def test_list_feedback_by_user_returns_newest_first() -> None:
    from rag.feedback.store import list_feedback_by_user

    older = Feedback(
        id=uuid4(), query_id=uuid4(), user_id="alice", rating="up",
        created_at=datetime.now(UTC) - timedelta(hours=2),
    )
    newer = Feedback(
        id=uuid4(), query_id=uuid4(), user_id="alice", rating="down",
        created_at=datetime.now(UTC),
    )
    db = _FakeSession()
    db._execute_result = [(newer,), (older,)]

    results = await list_feedback_by_user(db, "alice", limit=50)
    assert len(results) == 2
    assert results[0] is newer
    assert results[1] is older


# ---------------------------------------------------------------------------
# list_downvoted_queries
# ---------------------------------------------------------------------------
def _make_query(qid: UUID | None = None, question: str = "test") -> Query:
    return Query(
        id=qid or uuid4(),
        user_id="alice",
        question=question,
        retrieved=[],
        latency_ms=100,
    )


async def test_list_downvoted_queries_returns_distinct_queries() -> None:
    from rag.feedback.store import list_downvoted_queries

    q1 = _make_query(question="Q1")
    db = _FakeSession()
    db._execute_result = [(q1,)]

    results = await list_downvoted_queries(db, since_days=7)
    assert len(results) == 1
    assert results[0].question == "Q1"


async def test_list_downvoted_queries_empty_when_none() -> None:
    from rag.feedback.store import list_downvoted_queries

    db = _FakeSession()
    db._execute_result = []

    results = await list_downvoted_queries(db, since_days=7)
    assert results == []