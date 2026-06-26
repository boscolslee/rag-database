"""Document loaders — one per supported source format."""

from __future__ import annotations

from rag.api.schemas import DocumentType
from rag.core.exceptions import ValidationError
from rag.ingest.loaders.base import DocumentLoader, ParsedSection
from rag.ingest.loaders.docx import DocxLoader
from rag.ingest.loaders.html import HtmlLoader
from rag.ingest.loaders.markdown import MarkdownLoader
from rag.ingest.loaders.pdf import PdfLoader


def get_loader(document_type: DocumentType | str) -> DocumentLoader:
    """Factory: return the loader for a document type.

    Raises ValidationError for unsupported types so the API returns a 422.
    """
    match DocumentType(document_type):
        case DocumentType.PDF:
            return PdfLoader()
        case DocumentType.DOCX:
            return DocxLoader()
        case DocumentType.HTML:
            return HtmlLoader()
        case DocumentType.MARKDOWN:
            return MarkdownLoader()
    raise ValidationError(f"Unsupported document type: {document_type}")


__all__ = [
    "DocumentLoader",
    "ParsedSection",
    "PdfLoader",
    "DocxLoader",
    "HtmlLoader",
    "MarkdownLoader",
    "get_loader",
]
