"""Bounded token windows with page-local overlap and embedding-safe metadata."""

from typing import Any

from app.config import settings
from app.models.documents import DocumentChunk, DocumentPage


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    tokenizer: Any = None,
    *,
    max_sequence_length: int | None = None,
    filename: str = "document.txt",
    page_number: int | None = None,
    start_index: int = 0,
) -> list[DocumentChunk]:
    """Chunk one page. chunk_size excludes special tokens; token_count includes them.

    Callers supplying a tokenizer must also supply the embedding model's effective
    max_seq_length: tokenizer.model_max_length alone can exceed the model limit.
    Re-encode decoded passages because tokenization need not round-trip exactly.
    """
    size = settings.chunk_size if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap < size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
    if tokenizer is None:
        from app.core.embeddings import _get_model

        model = _get_model()
        tokenizer = model.tokenizer
        max_sequence_length = model.max_seq_length
    if not isinstance(max_sequence_length, int) or max_sequence_length <= 0:
        raise ValueError("A positive embedding max_sequence_length is required.")
    tokenizer_limit = getattr(tokenizer, "model_max_length", max_sequence_length)
    limit = min(max_sequence_length, tokenizer_limit)
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    if size + special_tokens > limit:
        raise ValueError(
            f"chunk_size {size} plus {special_tokens} special tokens exceeds "
            f"the embedding sequence limit {limit}."
        )
    if not text.strip():
        return []
    tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        while end > start:
            content = tokenizer.decode(
                tokens[start:end], skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()
            content_count = len(tokenizer.encode(content, add_special_tokens=False, truncation=False))
            token_count = len(tokenizer.encode(content, add_special_tokens=True, truncation=False))
            if content_count <= size and token_count <= limit:
                break
            end -= 1
        if end == start:
            raise ValueError("A token cannot be represented within the embedding token limit.")
        if content:
            chunks.append(DocumentChunk(
                content, filename, page_number, start_index + len(chunks), token_count
            ))
        # The final window is complete; never emit its overlap again.
        if end == len(tokens):
            break
        next_start = end - overlap
        if next_start <= start:
            raise ValueError("Overlap leaves no progress after token-limit adjustment; reduce overlap.")
        start = next_start
    return chunks


def chunk_document(
    pages: list[DocumentPage], *, tokenizer: Any, max_sequence_length: int,
    chunk_size: int | None = None, chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Keep PDF boundaries intact and assign zero-based document-wide indexes."""
    chunks: list[DocumentChunk] = []
    for page in pages:
        chunks.extend(chunk_text(
            page.content, chunk_size, chunk_overlap, tokenizer,
            max_sequence_length=max_sequence_length, filename=page.filename,
            page_number=page.page_number, start_index=len(chunks),
        ))
    return chunks
