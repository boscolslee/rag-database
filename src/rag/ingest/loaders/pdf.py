"""PDF loader — page-aware text extraction.

Uses pypdf for text. Tables and scanned PDFs (OCR) are noted as TODOs: this is
the trickiest format for mixed enterprise data, so the loader is structured to
later accept a pluggable extraction backend (pdfplumber/unstructured/OCR).
"""

from __future__ import annotations

from rag.core.logging import get_logger
from rag.ingest.loaders.base import DocumentLoader, ParsedSection

log = get_logger("rag.ingest.loaders.pdf")


class PdfLoader(DocumentLoader):
    """Extract text page-by-page from a PDF."""

    def load(self, source: bytes | str) -> list[ParsedSection]:
        """TODO(phase-ingestion):
        1. If source is str, treat as a file path; else raw bytes.
        2. Iterate pages with pypdf.PdfReader, extract page.extract_text().
        3. Optionally detect headings via font-size heuristics or a layout
           lib (pdfplumber). Tables → TODO (table-aware chunking).
        4. Skip empty pages.
        """
        log.info("pdf.load", source_type=type(source).__name__)
        raise NotImplementedError("Phase 1: pypdf page extraction")
