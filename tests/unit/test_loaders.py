"""Unit tests for the format loaders (no I/O, no DB)."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_markdown_splits_by_heading() -> None:
    from rag.ingest.loaders.markdown import MarkdownLoader

    md = """# Onboarding

Welcome to the company.

## IT Setup

Get your laptop here.

## HR

Benefits and leave."""
    sections = MarkdownLoader().load(md)
    assert [s.heading for s in sections] == ["Onboarding", "IT Setup", "HR"]
    assert "Benefits and leave." in sections[-1].text
    assert all(s.text for s in sections)  # no empty sections


def test_markdown_no_headings_is_single_section() -> None:
    from rag.ingest.loaders.markdown import MarkdownLoader

    sections = MarkdownLoader().load("Just plain text, no headings.")
    assert len(sections) == 1
    assert sections[0].heading is None
    assert sections[0].text == "Just plain text, no headings."


def test_markdown_accepts_bytes() -> None:
    from rag.ingest.loaders.markdown import MarkdownLoader

    sections = MarkdownLoader().load(b"# Title\nbody")
    assert sections[0].heading == "Title"


def test_html_strips_boilerplate_and_splits() -> None:
    from rag.ingest.loaders.html import HtmlLoader

    html = """<html><body>
      <nav>navigation junk</nav>
      <script>alert(1)</script>
      <main>
        <h1>Policy</h1>
        <p>Employees must follow the policy.</p>
        <h2>Leave</h2>
        <p>20 days per year.</p>
      </main>
    </body></html>"""
    sections = HtmlLoader().load(html)
    headings = [s.heading for s in sections]
    assert "Policy" in headings
    assert "Leave" in headings
    assert all("navigation junk" not in s.text for s in sections)
    assert all("alert" not in s.text for s in sections)


def test_html_prefers_main_over_body() -> None:
    from rag.ingest.loaders.html import HtmlLoader

    html = "<body><p>outside</p><main><h1>Inside</h1><p>main text</p></main></body>"
    sections = HtmlLoader().load(html)
    assert any(s.heading == "Inside" for s in sections)
    assert all("outside" not in s.text for s in sections)


def test_get_loader_dispatches_by_type() -> None:
    from rag.ingest.loaders import get_loader
    from rag.ingest.loaders.base import DocumentLoader
    from rag.ingest.loaders.markdown import MarkdownLoader
    from rag.ingest.loaders.pdf import PdfLoader

    assert isinstance(get_loader("markdown"), MarkdownLoader)
    assert isinstance(get_loader("pdf"), PdfLoader)
    assert isinstance(get_loader("MARKDOWN"), DocumentLoader)  # case-insensitive
    assert isinstance(get_loader(" PDF "), PdfLoader)  # whitespace-trimmed


def test_get_loader_rejects_unknown_type() -> None:
    from rag.core.exceptions import ValidationError
    from rag.ingest.loaders import get_loader

    with pytest.raises(ValidationError):
        get_loader("bogus")
