"""Single-document indexing and exact cosine retrieval with PostgreSQL."""
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import psycopg
from pgvector import Vector
from psycopg import sql

from app.config import settings
from app.models.documents import DocumentChunk, RetrievalResult
from app.core.embeddings import DIMENSION, get_embedding, get_embeddings, validate_vectors


class StorageError(RuntimeError):
    """Public-safe failure at the storage boundary."""


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """Use one short-lived transaction per operation via the Session pooler."""
    url = settings.database_url.get_secret_value().strip()
    if not url:
        raise StorageError("Database is not configured.")
    ca = settings.database_ssl_root_cert or str(
        Path(__file__).resolve().parents[2] / "data/supabase-ca.crt"
    )
    try:
        with psycopg.connect(url, sslmode="verify-full", sslrootcert=ca,
                             connect_timeout=10, prepare_threshold=None) as db:
            yield db
    except (psycopg.Error, OSError, ValueError):
        raise StorageError("Document storage unavailable.") from None


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional array.")
    values = validate_vectors(values, values.shape[0])
    # Float64 norms avoid overflow for large but finite float32 inputs.
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    return np.ascontiguousarray(values / norms, dtype=np.float32)


class VectorStore:
    """Only the backend can access this private schema. Tests inject their own schema."""

    def __init__(self, schema: str = "knowvia") -> None:
        self.documents = sql.Identifier(schema, "documents")
        self.chunks = sql.Identifier(schema, "document_chunks")

    def is_empty(self) -> bool:
        with connection() as db:
            return db.execute(sql.SQL("SELECT NOT EXISTS (SELECT FROM {})").format(
                self.chunks)).fetchone()[0]

    def replace_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Embed before the transaction. The singleton upsert serializes writers."""
        if not chunks or any(not isinstance(c, DocumentChunk) or not c.content.strip() for c in chunks):
            raise ValueError("Indexing requires nonempty DocumentChunk records.")
        filename = chunks[0].filename
        if not filename.strip() or any(c.filename != filename for c in chunks):
            raise ValueError("Indexing requires one document filename.")
        vectors = _normalize(validate_vectors(get_embeddings([c.content for c in chunks]), len(chunks)))
        rows = [(c.chunk_index, c.page_number, c.token_count, c.content, Vector(v).to_text())
                for c, v in zip(chunks, vectors, strict=True)]
        self._replace(filename, rows)

    def _replace(self, filename: str, rows: list[tuple]) -> None:
        with connection() as db, db.cursor() as cur:
            cur.execute(sql.SQL("""
                INSERT INTO {} (id, filename) VALUES (1, %s)
                ON CONFLICT (id) DO UPDATE SET filename = EXCLUDED.filename, indexed_at = now()
            """).format(self.documents), (filename,))
            cur.execute(sql.SQL("DELETE FROM {} WHERE document_id = 1").format(self.chunks))
            cur.executemany(sql.SQL("""
                INSERT INTO {} (document_id, chunk_index, page_number, token_count, content, embedding)
                VALUES (1, %s, %s, %s, %s, %s::extensions.vector)
            """).format(self.chunks), rows)
            if cur.rowcount != len(rows):
                raise StorageError("Unexpected indexed vector count.")

    def search(self, query: str, k: int | None = None) -> list[RetrievalResult]:
        """One SQL statement reads metadata and scores from the same committed snapshot."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Question must be a nonempty string.")
        k = settings.top_k if k is None else k
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if self.is_empty():
            return []
        vector = np.asarray(get_embedding(query.strip()))
        if vector.shape != (DIMENSION,):
            raise ValueError("Question embedding must be a 384-dimensional vector.")
        return self._nearest(Vector(_normalize(vector.reshape(1, -1))[0]).to_text(), k)

    def _nearest(self, vector: str, k: int) -> list[RetrievalResult]:
        statement = sql.SQL("""
            SELECT c.content, d.filename, c.page_number, c.chunk_index, c.token_count,
                   1 - (c.embedding OPERATOR(extensions.<=>) %s::extensions.vector) AS score
            FROM {} AS c JOIN {} AS d ON d.id = c.document_id
            ORDER BY score DESC, c.chunk_index ASC LIMIT %s
        """).format(self.chunks, self.documents)
        with connection() as db:
            rows = db.execute(statement, (vector, k)).fetchall()
        return [RetrievalResult(*row) for row in rows]


vector_store = VectorStore()
