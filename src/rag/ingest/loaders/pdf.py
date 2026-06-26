"""PDF loader — page-aware text extraction.

Uses pypdf for text. Tables and scanned PDFs (OCR) are noted as TODOs: this is
the trickiest format for mixed enterprise data, so the loader is structured to
later accept a pluggable extraction backend (pdfplumber/unstructured/OCR).
"""

from __future__ import annotations

import io

from rag.core.logging import get_logger
from rag.ingest.loaders.base import DocumentLoader, ParsedSection

log = get_logger("rag.ingest.loaders.pdf")


class PdfLoader(DocumentLoader):
    """Extract text page-by-page from a PDF."""

    def load(self, source: bytes | str) -> list[ParsedSection]:
        from pypdf import PdfReader

        # str → file path; bytes → in-memory document.
        reader = PdfReader(source) if isinstance(source, str) else PdfReader(io.BytesIO(source))

        sections: list[ParsedSection] = []
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                log.warning("pdf.page_failed", page=page_num)
                text = ""
            text = text.strip()
            if text:
                sections.append(ParsedSection(text=text, page=page_num))

        log.info(
            "pdf.load",
            sections=len(sections),
            pages=len(reader.pages),
            source_type=type(source).__name__,
        )
        return sections
