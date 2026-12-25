"""Offline tokenizer double; no pretrained model or network is used."""

from datetime import datetime, timezone
import os
from pathlib import Path
from uuid import UUID, uuid4

TEST_OWNER = UUID(int=1)

import pytest
from pgvector import Vector
from psycopg import sql

from app.core.vector_store import DuplicateDocument, VectorStore, connection
from app.models.documents import DocumentMetadata, RetrievalResult


class FakeTokenizer:
    model_max_length = 512

    def __init__(self):
        self.decode_calls = 0

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def encode(self, text, add_special_tokens=False, **kwargs):
        words = text.split()
        return ["[CLS]", *words, "[SEP]"] if add_special_tokens else words

    def decode(self, tokens, **kwargs):
        self.decode_calls += 1
        # Fail promptly if final-overlap nontermination regresses.
        assert self.decode_calls < 10000, "Chunk loop failed to terminate"
        return " ".join(tokens)


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture(autouse=True)
def preparation_defaults(monkeypatch):
    """Unit tests do not depend on a developer's local chunk settings."""
    from app.config import settings

    monkeypatch.setattr(settings, "chunk_size", 200)
    monkeypatch.setattr(settings, "chunk_overlap", 50)


class MemoryStore(VectorStore):
    """Test double for the two SQL operations only."""

    def __init__(self):
        self.records = {}
        self.next_id = 2

    def is_empty(self):
        return not self.records

    def _exists(self, digest):
        return any(doc.content_hash == digest for doc, _ in self.records.values())

    def _insert(self, filename, digest, size, rows):
        if self._exists(digest):
            raise DuplicateDocument
        key = self.next_id
        self.next_id += 1
        self.records[key] = (DocumentMetadata(key, filename, datetime.now(timezone.utc),
                                              digest, size, Path(filename).suffix[1:].lower()), rows)
        return key

    def list_documents(self, limit=50, offset=0):
        return [doc for doc, _ in reversed(self.records.values())][offset:offset + limit]

    def get_document(self, document_id):
        return self.records[document_id][0] if document_id in self.records else None

    def delete_document(self, document_id):
        return self.records.pop(document_id, None) is not None

    def _nearest(self, vector, k, document_id):
        query = Vector.from_text(vector).to_numpy()
        matches = [RetrievalResult(content, doc.filename, page, index, count,
                                   float(query @ Vector.from_text(value).to_numpy()), doc.id)
                   for doc, rows in self.records.values()
                   if document_id is None or doc.id == document_id
                   for index, page, count, content, value in rows]
        return sorted(matches, key=lambda r: (-r.similarity_score, r.document_id, r.chunk_index))[:k]


@pytest.fixture
def memory_store():
    return MemoryStore()


@pytest.fixture
def database_schema(request):
    """Opt-in only. Never use the application schema for synthetic writes."""
    if os.getenv("KNOWVIA_TEST_DATABASE") != "isolated":
        pytest.skip("Set KNOWVIA_TEST_DATABASE=isolated for disposable pgvector tests")
    name = "knowvia_test_" + uuid4().hex
    migration = (Path(__file__).resolve().parents[1] / "migrations/001_document_storage.sql").read_text()
    # Only create the private tables. Extension installation is an operator action.
    ddl = migration[migration.index("CREATE SCHEMA"):migration.index("COMMIT;")]
    with connection() as db:
        db.execute(ddl.replace("knowvia", name))
        if getattr(request, "param", None) == "legacy":
            db.execute(sql.SQL("INSERT INTO {}.documents (id, filename) VALUES (1, 'old.pdf')").format(
                sql.Identifier(name)))
            db.execute(sql.SQL("""
                INSERT INTO {}.document_chunks VALUES
                (1, 0, 1, 3, 'legacy synthetic', %s::extensions.vector)
            """).format(sql.Identifier(name)), (Vector([1.] * 384).to_text(),))
        upgrade = (Path(__file__).resolve().parents[1] / "migrations/002_multi_document.sql").read_text()
        db.execute(upgrade.split("BEGIN;", 1)[1].split("COMMIT;", 1)[0].replace("knowvia", name))
        auth = (Path(__file__).resolve().parents[1] / "migrations/003_authentication.sql").read_text()
        db.execute(auth.split("BEGIN;", 1)[1].split("COMMIT;", 1)[0].replace("knowvia", name))
        history = (Path(__file__).resolve().parents[1] / "migrations/004_conversation_history.sql").read_text()
        db.execute(history.split("BEGIN;", 1)[1].split("COMMIT;", 1)[0].replace("knowvia", name))
        db.execute(sql.SQL("INSERT INTO {}.users(id,email,password_hash) VALUES (%s,%s,%s)").format(
            sql.Identifier(name)), (TEST_OWNER, "tester@example.org", "$argon2id$disabled"))
    try:
        yield name
    finally:
        with connection() as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(name)))
