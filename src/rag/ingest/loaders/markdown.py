"""Markdown loader — the cleanest format, split on ATX headings.

Headings carry semantic structure, so we split each ``#``/``##`` block into its
own ParsedSection. This preserves topic boundaries for chunking.
"""

from __future__ import annotations

import re

from rag.ingest.loaders.base import DocumentLoader, ParsedSection

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


class MarkdownLoader(DocumentLoader):
    """Split a Markdown document into sections by heading."""

    def load(self, source: bytes | str) -> list[ParsedSection]:
        text = source.decode("utf-8") if isinstance(source, bytes) else source
        return _split_by_headings(text)


def _split_by_headings(text: str) -> list[ParsedSection]:
    """Yield one ParsedSection per heading-delimited block.

    Text before the first heading (if any) becomes a section with ``heading=None``.
    Empty sections are dropped so they don't produce zero-length chunks.
    """
    matches = list(_HEADING.finditer(text))
    if not matches:
        body = text.strip()
        return [ParsedSection(text=body)] if body else []

    sections: list[ParsedSection] = []

    # Leading content before the first heading.
    first_start = matches[0].start()
    if first_start > 0:
        leading = text[:first_start].strip()
        if leading:
            sections.append(ParsedSection(text=leading))

    for i, m in enumerate(matches):
        heading = m.group(2).strip() or None
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append(ParsedSection(text=body, heading=heading))

    return sections
