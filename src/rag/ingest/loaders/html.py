"""HTML loader — clean-then-extract.

Strips boilerplate (nav/footer/script) and converts the main content to text.
BeautifulSoup handles parsing; markdownify normalizes the cleaned tree.
"""

from __future__ import annotations

from rag.core.logging import get_logger
from rag.ingest.loaders.base import DocumentLoader, ParsedSection

log = get_logger("rag.ingest.loaders.html")


class HtmlLoader(DocumentLoader):
    """Extract main-content text from HTML."""

    def load(self, source: bytes | str) -> list[ParsedSection]:
        """TODO(phase-ingestion):
        1. Decode to str (respect <meta charset>).
        2. BeautifulSoup parse; drop <script>, <style>, <nav>, <footer>.
        3. Prefer <main>/<article> if present, else <body>.
        4. Split on <h1>..<h6> → ParsedSection per section.
        """
        log.info("html.load", source_type=type(source).__name__)
        raise NotImplementedError("Phase 1: BeautifulSoup HTML extraction")
