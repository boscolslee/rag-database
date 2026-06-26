"""DOCX loader — heading-structure-aware extraction.

python-docx exposes paragraphs + their style names, so we can split on Heading
styles and preserve document structure (far better than naive text extraction).
"""

from __future__ import annotations

import io
from collections.abc import Iterable

from rag.core.logging import get_logger
from rag.ingest.loaders.base import DocumentLoader, ParsedSection

log = get_logger("rag.ingest.loaders.docx")


def _is_heading(style_name: str) -> bool:
    name = style_name.strip().lower()
    return name.startswith("heading") or name == "title"


class DocxLoader(DocumentLoader):
    """Extract paragraphs grouped under their nearest heading."""

    def load(self, source: bytes | str) -> list[ParsedSection]:
        from docx import (
            Document,
        )  # local import: keeps loader importable without docx at collection time

        # str → file path; bytes → in-memory document.
        doc = Document(source) if isinstance(source, str) else Document(io.BytesIO(source))

        sections: list[ParsedSection] = []
        current_heading: str | None = None
        buffer: list[str] = []

        def flush() -> None:
            body = "\n".join(buffer).strip()
            if body:
                sections.append(ParsedSection(text=body, heading=current_heading))
            buffer.clear()

        for para in doc.paragraphs:
            text = para.text.strip()
            style = para.style.name if para.style is not None else ""
            if text and _is_heading(style):
                flush()
                current_heading = text
                continue
            if text:
                buffer.append(text)
        flush()

        # Flatten tables as an extra section so their content is retrievable.
        table_text = _flatten_tables(doc.tables)
        if table_text:
            sections.append(ParsedSection(text=table_text, heading="Tables"))

        log.info("docx.load", sections=len(sections), source_type=type(source).__name__)
        return sections


def _flatten_tables(tables: Iterable[object]) -> str:
    """Render tables as pipe-delimited rows so the chunker can index them."""
    rows: list[str] = []
    for table in tables:
        for row in getattr(table, "rows", []):
            cells = [getattr(c, "text", "").strip() for c in getattr(row, "cells", [])]
            if any(cells):
                rows.append(" | ".join(cells))
    return "\n".join(rows)
