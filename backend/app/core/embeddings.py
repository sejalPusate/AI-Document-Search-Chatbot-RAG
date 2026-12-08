"""Embedding generation using sentence-transformers."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from app.config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _get_model() -> "SentenceTransformer":
    """Load the embedding model once and cache it."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def get_embeddings(texts: list[str]) -> np.ndarray:
    """Encode a list of texts into embedding vectors."""
    if not texts:
        return np.array([]).reshape(0, _get_model().get_sentence_embedding_dimension())
    model = _get_model()
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def get_embedding(text: str) -> np.ndarray:
    """Encode a single text into an embedding vector."""
    return get_embeddings([text])[0]
