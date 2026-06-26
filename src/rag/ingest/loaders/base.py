"""Document loader abstraction.

Each loader turns a raw file/blob into plain text + structured metadata
(headings, page numbers, tables) that the chunker can split intelligently.
New formats are added by implementing :class:`DocumentLoader` and registering
in :func:`rag.ingest.loaders.get_loader`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedSection:
    """A semantically meaningful unit of a parsed document.

    Carrying ``heading`` and ``page`` lets the chunker keep related text
    together and lets retrieved passages cite their location.
    """

    text: str
    heading: str | None = None
    page: int | None = None


class DocumentLoader(ABC):
    """Contract for format-specific parsers."""

    @abstractmethod
    def load(self, source: bytes | str) -> list[ParsedSection]:
        """Parse ``source`` (raw bytes or a file path) into sections."""
        raise NotImplementedError
