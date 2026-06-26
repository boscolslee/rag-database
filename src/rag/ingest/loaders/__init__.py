"""Document loaders — one per supported source format.

``get_loader`` is intentionally string-based (it accepts the document type's
``.value``, e.g. ``"pdf"``) so the loader layer never imports the API schemas.
That keeps the import graph acyclic: routes → tasks → pipeline → loaders is a
one-way edge with no path back to ``rag.api``.
"""

from __future__ import annotations

from rag.core.exceptions import ValidationError
from rag.ingest.loaders.base import DocumentLoader, ParsedSection
from rag.ingest.loaders.docx import DocxLoader
from rag.ingest.loaders.html import HtmlLoader
from rag.ingest.loaders.markdown import MarkdownLoader
from rag.ingest.loaders.pdf import PdfLoader

_LOADERS: dict[str, type[DocumentLoader]] = {
    "pdf": PdfLoader,
    "docx": DocxLoader,
    "html": HtmlLoader,
    "markdown": MarkdownLoader,
}


def get_loader(document_type: str) -> DocumentLoader:
    """Factory: return the loader for a document type (case-insensitive).

    Raises ValidationError for unsupported types so the API returns a 422.
    """
    key = document_type.strip().lower()
    loader_cls = _LOADERS.get(key)
    if loader_cls is None:
        raise ValidationError(f"Unsupported document type: {document_type!r}")
    return loader_cls()


__all__ = [
    "DocumentLoader",
    "ParsedSection",
    "PdfLoader",
    "DocxLoader",
    "HtmlLoader",
    "MarkdownLoader",
    "get_loader",
]
