"""Typed document preparation records; indexes are document-wide and zero-based."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class DocumentPage:
    """One PDF page (1-based), or a TXT document with no page number."""

    content: str
    filename: str
    page_number: int | None


@dataclass(frozen=True)
class DocumentChunk:
    """Prepared passage. token_count includes embedding special tokens."""

    content: str
    filename: str
    page_number: int | None
    chunk_index: int
    token_count: int


@dataclass(frozen=True)
class RetrievalResult(DocumentChunk):
    """Cosine similarity is a ranking score, not answer confidence."""

    similarity_score: float
    document_id: int


@dataclass(frozen=True)
class DocumentMetadata:
    id: int
    filename: str
    indexed_at: datetime
    content_hash: str | None
    file_size: int | None
    file_type: str | None
