"""Atomic in-memory document snapshots using exact FAISS cosine search."""

from dataclasses import asdict
from threading import Lock
from typing import Any

import numpy as np

from app.config import settings
from app.models.documents import DocumentChunk, RetrievalResult
from app.core.embeddings import DIMENSION, get_embedding, get_embeddings, validate_vectors


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array.")
    values = validate_vectors(values, values.shape[0])
    # Float64 norms avoid overflow for large but finite float32 inputs.
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    return np.ascontiguousarray(values / norms, dtype=np.float32)


class VectorStore:
    """Single-document store; readers retain a coherent immutable snapshot."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._state: tuple[Any, tuple[DocumentChunk, ...]] | None = None

    def is_empty(self) -> bool:
        with self._lock:
            return self._state is None

    def clear(self) -> None:
        with self._lock:
            self._state = None

    def replace_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Build privately, then publish together. Failures retain the old index."""
        import faiss

        if not chunks or any(not isinstance(c, DocumentChunk) or not c.content.strip() for c in chunks):
            raise ValueError("Indexing requires nonempty DocumentChunk records.")
        records = tuple(chunks)
        vectors = validate_vectors(get_embeddings([c.content for c in records]), len(records))
        index = faiss.IndexFlatIP(DIMENSION)
        index.add(_normalize(vectors))
        if index.ntotal != len(records):
            raise ValueError("FAISS vector count does not match chunk count.")
        with self._lock:
            self._state = (index, records)

    def search(self, query: str, k: int | None = None) -> list[RetrievalResult]:
        """Return descending cosine matches, with no relevance threshold."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Question must be a nonempty string.")
        k = settings.top_k if k is None else k
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("top_k must be a positive integer.")
        with self._lock:
            snapshot = self._state
        if snapshot is None:
            return []
        index, records = snapshot
        vector = np.asarray(get_embedding(query.strip()))
        if vector.shape != (DIMENSION,):
            raise ValueError("Question embedding must be a 384-dimensional vector.")
        scores, indices = index.search(_normalize(vector.reshape(1, -1)), min(k, len(records)))
        results = []
        for score, position in zip(scores[0], indices[0]):
            if not 0 <= position < len(records) or not np.isfinite(score):
                raise RuntimeError("FAISS returned an invalid search result.")
            results.append(RetrievalResult(**asdict(records[position]), similarity_score=float(score)))
        return sorted(results, key=lambda result: result.similarity_score, reverse=True)


vector_store = VectorStore()
