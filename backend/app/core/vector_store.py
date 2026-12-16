"""Multi-document indexing and exact cosine retrieval with PostgreSQL."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Iterator
from uuid import UUID

import numpy as np
import psycopg
from pgvector import Vector
from psycopg import sql

from app.config import settings
from app.models.documents import DocumentChunk, DocumentMetadata, RetrievalResult
from app.core.embeddings import DIMENSION, get_embedding, get_embeddings, validate_vectors


class DuplicateDocument(Exception):
    """The original file bytes have already been indexed."""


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

    def __init__(self, user_id: UUID, schema: str = "knowvia") -> None:
        self.user_id = user_id
        self.documents = sql.Identifier(schema, "documents")
        self.chunks = sql.Identifier(schema, "document_chunks")

    def is_empty(self) -> bool:
        with connection() as db:
            return db.execute(sql.SQL("SELECT NOT EXISTS (SELECT FROM {} WHERE user_id=%s)").format(
                self.documents), (self.user_id,)).fetchone()[0]

    def list_documents(self, limit: int = 50, offset: int = 0) -> list[DocumentMetadata]:
        with connection() as db:
            rows = db.execute(sql.SQL("""
                SELECT id, filename, indexed_at, content_hash, file_size, file_type
                FROM {} WHERE user_id=%s ORDER BY id DESC LIMIT %s OFFSET %s
            """).format(self.documents), (self.user_id, limit, offset)).fetchall()
        return [DocumentMetadata(*row) for row in rows]

    def get_document(self, document_id: int) -> DocumentMetadata | None:
        with connection() as db:
            row = db.execute(sql.SQL("""
                SELECT id, filename, indexed_at, content_hash, file_size, file_type
                FROM {} WHERE user_id=%s AND id = %s
            """).format(self.documents), (self.user_id, document_id)).fetchone()
        return DocumentMetadata(*row) if row else None

    def delete_document(self, document_id: int) -> bool:
        with connection() as db:
            return db.execute(sql.SQL("DELETE FROM {} WHERE user_id=%s AND id = %s").format(
                self.documents), (self.user_id, document_id)).rowcount == 1

    def _exists(self, digest: str) -> bool:
        with connection() as db:
            return db.execute(sql.SQL("SELECT 1 FROM {} WHERE user_id=%s AND content_hash = %s").format(
                self.documents), (self.user_id, digest)).fetchone() is not None

    def ingest(self, chunks: list[DocumentChunk], content: bytes) -> int:
        """Skip known duplicates before embedding. The unique index resolves races."""
        if not content:
            raise ValueError("File is empty.")
        if not chunks or any(not isinstance(c, DocumentChunk) or not c.content.strip() for c in chunks):
            raise ValueError("Indexing requires nonempty DocumentChunk records.")
        filename = chunks[0].filename
        if not filename.strip() or any(c.filename != filename for c in chunks):
            raise ValueError("Indexing requires one document filename.")
        digest = sha256(content).hexdigest()
        if self._exists(digest):
            raise DuplicateDocument
        vectors = _normalize(validate_vectors(get_embeddings([c.content for c in chunks]), len(chunks)))
        rows = [(c.chunk_index, c.page_number, c.token_count, c.content, Vector(v).to_text())
                for c, v in zip(chunks, vectors, strict=True)]
        return self._insert(filename, digest, len(content), rows)

    def _insert(self, filename: str, digest: str, size: int, rows: list[tuple]) -> int:
        with connection() as db, db.cursor() as cur:
            cur.execute(sql.SQL("""
                INSERT INTO {} (user_id, filename, content_hash, file_size, file_type)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id, content_hash) DO NOTHING RETURNING id
            """).format(self.documents), (self.user_id, filename, digest, size, Path(filename).suffix[1:].lower()))
            inserted = cur.fetchone()
            if not inserted:
                raise DuplicateDocument
            document_id = inserted[0]
            cur.executemany(sql.SQL("""
                INSERT INTO {} (document_id, chunk_index, page_number, token_count, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::extensions.vector)
            """).format(self.chunks), ((document_id, *row) for row in rows))
            if cur.rowcount != len(rows):
                raise StorageError("Unexpected indexed vector count.")
        return document_id

    def search(self, query: str, k: int | None = None,
               document_id: int | None = None) -> list[RetrievalResult]:
        """One SQL statement reads metadata and scores from the same committed snapshot."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Question must be a nonempty string.")
        k = settings.top_k if k is None else k
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if document_id is not None and (type(document_id) is not int or not 0 < document_id < 2**63):
            raise ValueError("Invalid document ID.")
        if self.is_empty():
            return []
        vector = np.asarray(get_embedding(query.strip()))
        if vector.shape != (DIMENSION,):
            raise ValueError("Question embedding must be a 384-dimensional vector.")
        return self._nearest(Vector(_normalize(vector.reshape(1, -1))[0]).to_text(), k, document_id)

    def _nearest(self, vector: str, k: int, document_id: int | None) -> list[RetrievalResult]:
        statement = sql.SQL("""
            SELECT c.content, d.filename, c.page_number, c.chunk_index, c.token_count,
                   1 - (c.embedding OPERATOR(extensions.<=>) %s::extensions.vector) AS score, d.id
            FROM {} AS c JOIN {} AS d ON d.id = c.document_id
            WHERE d.user_id=%s AND (%s::bigint IS NULL OR d.id = %s::bigint)
            ORDER BY score DESC, d.id, c.chunk_index LIMIT %s
        """).format(self.chunks, self.documents)
        with connection() as db:
            rows = db.execute(statement, (vector, self.user_id, document_id, document_id, k)).fetchall()
        return [RetrievalResult(*row) for row in rows]
