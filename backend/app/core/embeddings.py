"""Shared MiniLM inference with validated inputs and bounded batches."""

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from app.config import settings

DIMENSION = 384
_model_lock = Lock()


@lru_cache(maxsize=1)
def _load_model() -> Any:
    from sentence_transformers import SentenceTransformer

    local = Path(__file__).resolve().parents[2] / "data/models/all-MiniLM-L6-v2"
    if local.is_dir() and settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2":
        return SentenceTransformer(str(local), local_files_only=True)
    return SentenceTransformer(settings.embedding_model)


def _get_model() -> Any:
    """Serialize cache misses so simultaneous first requests load only once."""
    with _model_lock:
        return _load_model()


def validate_vectors(vectors: np.ndarray, rows: int) -> np.ndarray:
    """Require finite nonzero 384-D float32 rows, including after conversion."""
    try:
        values = np.asarray(vectors, dtype=np.float32)
    except (ValueError, TypeError) as exc:
        raise ValueError("Embeddings must be numeric vectors.") from exc
    if values.shape != (rows, DIMENSION):
        raise ValueError(f"Expected embedding shape ({rows}, {DIMENSION}); got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Embeddings contain nonfinite values.")
    if rows and np.any(np.linalg.norm(values.astype(np.float64), axis=1) == 0):
        raise ValueError("Embeddings must have nonzero norms.")
    return np.ascontiguousarray(values)


def get_embeddings(texts: list[str]) -> np.ndarray:
    """Strip inputs identically for documents/queries; reject truncation."""
    if not isinstance(texts, list):
        raise ValueError("Embedding input must be a list of nonempty strings.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding input must contain nonempty strings.")
    if not texts:
        return np.empty((0, DIMENSION), dtype=np.float32)
    batch_size = settings.embedding_batch_size
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("embedding_batch_size must be a positive integer.")
    try:
        model = _get_model()
    except Exception as exc:
        raise RuntimeError("Embedding model could not be loaded.") from exc
    cleaned = [text.strip() for text in texts]
    limit = min(model.max_seq_length, model.tokenizer.model_max_length)
    for text in cleaned:
        if len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False)) > limit:
            raise ValueError(f"Embedding input exceeds the effective token limit {limit}; truncation is disabled.")
    batches = []
    for start in range(0, len(cleaned), batch_size):
        batch = cleaned[start:start + batch_size]
        try:
            encoded = model.encode(batch, batch_size=batch_size, convert_to_numpy=True,
                                   show_progress_bar=False)
        except Exception as exc:
            raise RuntimeError("Embedding generation failed.") from exc
        batches.append(validate_vectors(encoded, len(batch)))
    return np.concatenate(batches, axis=0)


def get_embedding(text: str) -> np.ndarray:
    """Use exactly the document embedding path for a question."""
    return get_embeddings([text])[0]
