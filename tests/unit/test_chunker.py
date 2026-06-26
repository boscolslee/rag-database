"""Unit tests for the Chunker (tiktoken, section-aware, overlap, content hash)."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def _section(text: str, heading: str | None = None):
    from rag.ingest.loaders.base import ParsedSection

    return ParsedSection(text=text, heading=heading)


def test_short_section_is_one_chunk() -> None:
    from rag.ingest.chunker import Chunker

    chunks = Chunker().chunk([_section("hello world", "Intro")], "doc-1")
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].ordinal == 0
    assert chunks[0].document_id == "doc-1"
    assert chunks[0].heading == "Intro"
    assert chunks[0].token_count > 0
    assert len(chunks[0].content_hash) == 64  # sha256 hex


def test_ordinals_are_monotonic_across_sections() -> None:
    from rag.ingest.chunker import Chunker

    chunks = Chunker().chunk(
        [_section("first section text"), _section("second section text"), _section("third")],
        "doc-1",
    )
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_chunks_never_cross_sections() -> None:
    from rag.ingest.chunker import Chunker

    # A long section that exceeds chunk_size should split, but each chunk stays
    # within that single section — no text from section A bleeds into section B.
    long_a = "alpha " * 1000
    long_b = "beta " * 1000
    chunks = Chunker().chunk([_section(long_a, "A"), _section(long_b, "B")], "doc-1")
    a_chunks = [c for c in chunks if "alpha" in c.text]
    b_chunks = [c for c in chunks if "beta" in c.text]
    assert len(a_chunks) >= 2  # the long section was split
    assert len(b_chunks) >= 2
    assert all("beta" not in c.text for c in a_chunks)
    assert all("alpha" not in c.text for c in b_chunks)


def test_content_hash_is_deterministic() -> None:
    from rag.ingest.chunker import Chunker

    chunks1 = Chunker().chunk([_section("identical text")], "doc-1")
    chunks2 = Chunker().chunk([_section("identical text")], "doc-2")
    assert chunks1[0].content_hash == chunks2[0].content_hash


def test_empty_sections_produce_no_chunks() -> None:
    from rag.ingest.chunker import Chunker

    chunks = Chunker().chunk([_section(""), _section("   ")], "doc-1")
    assert chunks == []


def test_overlap_must_be_less_than_chunk_size() -> None:
    from rag.ingest.chunker import Chunker

    c = Chunker()
    c._overlap = c._chunk_size  # invalid: overlap must be strictly smaller
    with pytest.raises(ValueError):
        c.chunk([_section("x")], "doc-1")
