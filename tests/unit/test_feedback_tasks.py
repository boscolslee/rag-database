"""Unit tests for the feedback-mining Celery task."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fake session for the mining task — supports async context manager protocol
# ---------------------------------------------------------------------------
class _FakeSession:
    """Async context manager that returns stored Query objects from execute()."""

    def __init__(self, queries: list[object]) -> None:
        self._queries = queries

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    async def execute(self, _stmt: object) -> _FakeResult:
        return _FakeResult([(q,) for q in self._queries])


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


class _FakeQuery:
    def __init__(self, question: str, retrieved: list[dict[str, object]]) -> None:
        self.question = question
        self.retrieved = retrieved


# ---------------------------------------------------------------------------
# mine_candidates
# ---------------------------------------------------------------------------
async def test_mine_candidates_writes_candidates_file(tmp_path: Path, monkeypatch) -> None:
    from rag.feedback import tasks

    q = _FakeQuery(
        question="What is the leave policy?",
        retrieved=[
            {"chunk_id": "c1", "text": "20 days leave", "score": 0.9},
            {"chunk_id": "c2", "text": "sick leave is...", "score": 0.7},
        ],
    )
    fake_session = _FakeSession(queries=[q])

    # get_session_factory() must return a callable whose invocation returns
    # the async context manager (mimicking async_sessionmaker).
    class _FakeSessionMaker:
        def __call__(self) -> _FakeSession:
            return fake_session

    monkeypatch.setattr(tasks, "get_session_factory", lambda: _FakeSessionMaker())

    # Patch the candidates file path to write into tmp_path.
    candidates_path = tmp_path / "candidates.jsonl"
    monkeypatch.setattr(tasks, "_CANDIDATES_PATH", candidates_path)

    count = await tasks._mine_candidates_async()
    assert count == 1

    # Read back and verify.
    lines = candidates_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    candidate = json.loads(lines[0])
    assert candidate["question"] == "What is the leave policy?"
    assert candidate["expected_answer"] is None
    assert candidate["expected_chunk_ids"] == ["c1", "c2"]
    assert "candidate" in candidate["tags"]
    assert "mined-from-feedback" in candidate["tags"]


async def test_mine_candidates_returns_zero_when_no_downvotes(monkeypatch) -> None:
    from rag.feedback import tasks

    fake_session = _FakeSession(queries=[])

    class _FakeSessionMaker:
        def __call__(self) -> _FakeSession:
            return fake_session

    monkeypatch.setattr(tasks, "get_session_factory", lambda: _FakeSessionMaker())

    count = await tasks._mine_candidates_async()
    assert count == 0


def test_mine_candidates_task_is_registered() -> None:
    """The Celery task is importable and properly decorated."""
    from rag.feedback.tasks import mine_candidates

    assert callable(mine_candidates)
    assert mine_candidates.name == "rag.feedback.mine_candidates"