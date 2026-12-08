"""Token-based text chunking with overlap."""

from __future__ import annotations

from app.config import settings


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    tokenizer=None,
) -> list[str]:
    """
    Split text into chunks of roughly `chunk_size` tokens with `chunk_overlap` overlap.
    Uses the same tokenizer as the embedding model for consistency.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    if not text or not text.strip():
        return []

    if tokenizer is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(settings.embedding_model)
        tokenizer = model.tokenizer

    tokens = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
        return_tensors=None,
    )
    if not tokens:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text_str = tokenizer.decode(
            chunk_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        if chunk_text_str.strip():
            chunks.append(chunk_text_str.strip())
        start = end - chunk_overlap
        if start >= len(tokens):
            break
        if chunk_overlap >= chunk_size:
            start = start + chunk_overlap - chunk_size

    return chunks
