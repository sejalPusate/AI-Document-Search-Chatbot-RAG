"""Opt-in real PostgreSQL tests. No hosted generation or application-schema writes."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from psycopg import sql

from app.core.vector_store import StorageError, VectorStore, connection
from app.models.documents import DocumentChunk

pytestmark = pytest.mark.database
storage = importlib.import_module("app.core.vector_store")


def test_postgres_cosine_rollback_and_cascade(database_schema, monkeypatch):
    store = VectorStore(database_schema)
    assert store.is_empty()
    vectors = np.zeros((4, 384), dtype=np.float32)
    vectors[:, :2] = [[-1, 0], [3, 4], [10, 0], [1, 0]]
    monkeypatch.setattr(storage, "get_embeddings", lambda texts: vectors[:len(texts)])
    monkeypatch.setattr(storage, "get_embedding", lambda _: vectors[2])
    records = [DocumentChunk("Synthetic ' text " + str(i), "test's.pdf", i + 1, i, 7)
               for i in range(4)]
    store.replace_chunks(records)
    reader = VectorStore(database_schema)
    matches = reader.search("synthetic", 10)
    assert [r.chunk_index for r in matches] == [2, 3, 1, 0]
    assert [r.similarity_score for r in matches] == pytest.approx([1, 1, .6, -1])
    assert (matches[0].filename, matches[0].page_number, matches[0].token_count) == ("test's.pdf", 3, 7)
    assert reader.search("synthetic", 2) == matches[:2]
    # Violate the PK on the second insert, after the old rows were deleted.
    duplicate = DocumentChunk("Synthetic replacement", "new.txt", None, 0, 3)
    with pytest.raises(StorageError):
        store.replace_chunks([duplicate, duplicate])
    assert reader.search("synthetic", 10) == matches
    store.replace_chunks([duplicate])
    result, = reader.search("synthetic")
    assert result.filename == "new.txt" and result.page_number is None
    with connection() as db:
        db.execute(sql.SQL("DELETE FROM {}").format(store.documents))
    assert reader.is_empty()


@pytest.mark.integration
def test_restart_persistence(database_schema):
    """Two fresh Python backend processes share only a temporary PostgreSQL schema."""
    if not os.getenv("KNOWVIA_TEST_MODEL_DIR"):
        pytest.skip("Opt in with a local MiniLM snapshot")
    script = """
import sys
from fastapi.testclient import TestClient
from app.api import routes
from app.core import llm
from app.core.vector_store import VectorStore
from app.main import app
schema, phase = sys.argv[1:]
assert schema.startswith('knowvia_test_')
routes.vector_store = VectorStore(schema)
llm.generate_answer = lambda question, chunks: 'mocked generation'
with TestClient(app) as client:
    if phase == 'write':
        assert routes.vector_store.is_empty()
        response = client.post('/upload', files={'file': ('synthetic.txt', b'Synthetic leave entitlement is 17 days.')})
        assert response.status_code == 200
        assert response.json() == {'message': 'Document indexed successfully'}
        assert client.post('/upload', files={'file': ('bad.pdf', b'broken')}).status_code == 400
    else:
        response = client.post('/ask', json={'question': 'How many leave days?'})
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {'answer', 'sources'} and body['answer'] == 'mocked generation'
        assert len(body['sources']) == 1 and '17' in body['sources'][0]
"""
    for phase in ("write", "read"):
        result = subprocess.run(
            [sys.executable, "-c", script, database_schema, phase],
            cwd=Path(__file__).resolve().parents[1], timeout=180, capture_output=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                 "LLM_ENABLED": "false"},
        )
        assert result.returncode == 0, f"Backend process failed during {phase}"
