"""HTML loader — clean-then-extract.

Strips boilerplate (nav/footer/script) and converts the main content to text.
BeautifulSoup handles parsing; the cleaned tree is split on heading tags.
"""

from __future__ import annotations

import re
from typing import Any

from rag.core.logging import get_logger
from rag.ingest.loaders.base import DocumentLoader, ParsedSection

log = get_logger("rag.ingest.loaders.html")

_BOILERPLATE = ("script", "style", "nav", "footer", "header", "aside", "form")
_HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_WHITESPACE = re.compile(r"\s+")


class HtmlLoader(DocumentLoader):
    """Extract main-content text from HTML."""

    def load(self, source: bytes | str) -> list[ParsedSection]:
        from bs4 import BeautifulSoup

        if isinstance(source, bytes):
            soup = BeautifulSoup(source, "html.parser")
        else:
            soup = BeautifulSoup(source, "html.parser")

        for tag in soup(_BOILERPLATE):
            tag.decompose()

        root = soup.find("main") or soup.find("article") or soup.body or soup
        sections = _split_by_heading_tags(root, _HEADING_TAGS)
        log.info("html.load", sections=len(sections), source_type=type(source).__name__)
        return sections


def _split_by_heading_tags(root: Any, heading_tags: tuple[str, ...]) -> list[ParsedSection]:
    """Walk the cleaned root, starting a new section at each heading tag.

    Children are duck-typed via ``getattr`` because BeautifulSoup is untyped;
    a child with a ``.name`` attribute is a tag, otherwise it's a text node.
    """
    sections: list[ParsedSection] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = _WHITESPACE.sub(" ", "\n".join(buffer)).strip()
        if body:
            sections.append(ParsedSection(text=body, heading=current_heading))
        buffer.clear()

    for child in getattr(root, "children", []):
        name = getattr(child, "name", None)
        if not name:
            # NavigableString — append raw text.
            text = str(child).strip()
            if text:
                buffer.append(text)
            continue
        name = name.lower()
        if name in heading_tags:
            flush()
            current_heading = child.get_text(strip=True) or None
        else:
            text = child.get_text(separator=" ", strip=True)
            if text:
                buffer.append(text)
    flush()
    return sections
