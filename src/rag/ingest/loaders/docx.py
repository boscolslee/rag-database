"""DOCX loader — heading-structure-aware extraction.

python-docx exposes paragraphs + their style names, so we can split on Heading
styles and preserve document structure (far better than naive text extraction).
"""

from __future__ import annotations

from rag.core.logging import get_logger
from rag.ingest.loaders.base import DocumentLoader, ParsedSection

log = get_logger("rag.ingest.loaders.docx")


class DocxLoader(DocumentLoader):
    """Extract paragraphs grouped under their nearest heading."""

    def load(self, source: bytes | str) -> list[ParsedSection]:
        """TODO(phase-ingestion):
        1. python-docx.Document(source).
        2. Walk paragraphs; track current heading from style names
           starting with "Heading".
        3. Accumulate body text per heading → ParsedSection.
        4. Optionally extract tables as flattened text sections.
        """
        log.info("docx.load", source_type=type(source).__name__)
        raise NotImplementedError("Phase 1: python-docx extraction")
