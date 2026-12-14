"""Offline tokenizer double; no pretrained model or network is used."""

import os
from pathlib import Path
from uuid import uuid4

import pytest
from pgvector import Vector
from psycopg import sql

from app.core.vector_store import VectorStore, connection
from app.models.documents import RetrievalResult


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
        self.state = None

    def is_empty(self):
        return self.state is None

    def _replace(self, filename, rows):
        self.state = filename, rows

    def _nearest(self, vector, k):
        filename, rows = self.state
        query = Vector.from_text(vector).to_numpy()
        matches = [RetrievalResult(content, filename, page, index, count,
                                   float(query @ Vector.from_text(value).to_numpy()))
                   for index, page, count, content, value in rows]
        return sorted(matches, key=lambda r: (-r.similarity_score, r.chunk_index))[:k]


@pytest.fixture
def memory_store():
    return MemoryStore()


@pytest.fixture
def database_schema():
    """Opt-in only. Never use the application schema for synthetic writes."""
    if os.getenv("KNOWVIA_TEST_DATABASE") != "isolated":
        pytest.skip("Set KNOWVIA_TEST_DATABASE=isolated for disposable pgvector tests")
    name = "knowvia_test_" + uuid4().hex
    migration = (Path(__file__).resolve().parents[1] / "migrations/001_document_storage.sql").read_text()
    # Only create the private tables. Extension installation is an operator action.
    ddl = migration[migration.index("CREATE SCHEMA"):migration.index("COMMIT;")]
    with connection() as db:
        db.execute(ddl.replace("knowvia", name))
    try:
        yield name
    finally:
        with connection() as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(name)))
