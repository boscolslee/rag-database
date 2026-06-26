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
        """TODO(phase-ingestion):
        1. Decode if bytes.
        2. Split on _HEADING; attach the matched heading text to each body.
        3. Yield one ParsedSection per heading block.
        """
        raise NotImplementedError("Phase 1: markdown heading split")
