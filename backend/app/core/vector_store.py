"""In-memory FAISS vector store for document chunks (cosine similarity)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from app.config import settings
from app.models.documents import DocumentChunk
from app.core.embeddings import get_embedding, get_embeddings


def _normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize for cosine similarity via dot product."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return (x / norm).astype(np.float32)


class VectorStore:
    """FAISS-backed in-memory store for a single document session."""

    def __init__(self) -> None:
        self._index: Any = None  # faiss.IndexFlatIP
        self._chunks: list[DocumentChunk] = []
        self._dim: Optional[int] = None

    def is_empty(self) -> bool:
        return len(self._chunks) == 0

    def clear(self) -> None:
        self._index = None
        self._chunks = []
        self._dim = None

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Index text chunks: compute embeddings and add to FAISS (cosine similarity)."""
        import faiss

        if not chunks:
            return
        embeddings = get_embeddings([chunk.content for chunk in chunks])
        embeddings = _normalize(embeddings)
        dim = embeddings.shape[1]
        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)
            self._dim = dim
        elif self._dim != dim:
            raise ValueError("Embedding dimension mismatch with existing index.")
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self, query: str, k: int | None = None) -> list[DocumentChunk]:
        """Return top-k most similar chunks for the query (cosine similarity)."""
        k = k or settings.top_k
        if self.is_empty():
            return []
        k = min(k, len(self._chunks))
        query_embedding = get_embedding(query).reshape(1, -1)
        query_embedding = _normalize(query_embedding)
        scores, indices = self._index.search(query_embedding, k)
        return [self._chunks[i] for i in indices[0].tolist()]


# Single global store for the MVP (single document session)
vector_store = VectorStore()
