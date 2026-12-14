"""Typed document preparation records; indexes are document-wide and zero-based."""

from dataclasses import dataclass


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
