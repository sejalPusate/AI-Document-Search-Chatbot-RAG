"""Opt-in real PostgreSQL tests. No hosted generation or application-schema writes."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from conftest import TEST_OWNER
from concurrent.futures import ThreadPoolExecutor

from app.core.vector_store import DuplicateDocument, StorageError, VectorStore
from app.models.documents import DocumentChunk

pytestmark = pytest.mark.database
storage = importlib.import_module("app.core.vector_store")


def test_postgres_cosine_rollback_and_cascade(database_schema, monkeypatch):
    store = VectorStore(TEST_OWNER, database_schema)
    assert store.is_empty()
    vectors = np.zeros((4, 384), dtype=np.float32)
    vectors[:, :2] = [[-1, 0], [3, 4], [10, 0], [1, 0]]
    monkeypatch.setattr(storage, "get_embeddings", lambda texts: vectors[:len(texts)])
    monkeypatch.setattr(storage, "get_embedding", lambda _: vectors[2])
    records = [DocumentChunk("Synthetic ' text " + str(i), "test's.pdf", i + 1, i, 7)
               for i in range(4)]
    first = store.ingest(records, b"first")
    reader = VectorStore(TEST_OWNER, database_schema)
    matches = reader.search("synthetic", 10)
    assert [r.chunk_index for r in matches] == [2, 3, 1, 0]
    assert [r.similarity_score for r in matches] == pytest.approx([1, 1, .6, -1])
    assert (matches[0].filename, matches[0].page_number, matches[0].token_count) == ("test's.pdf", 3, 7)
    assert reader.search("synthetic", 2) == matches[:2]
    assert all(r.document_id == first for r in matches)
    other = DocumentChunk("Synthetic additional", "new.txt", None, 0, 3)
    # Fail after inserting a new parent and its first chunk.
    with pytest.raises(StorageError):
        store.ingest([other, other], b"second")
    assert reader.search("synthetic", 10) == matches
    assert [d.id for d in reader.list_documents()] == [first]
    second = store.ingest([other], b"second")
    assert {r.document_id for r in reader.search("synthetic", 10)} == {first, second}
    result, = reader.search("synthetic", document_id=second)
    assert result.filename == "new.txt" and result.page_number is None
    assert reader.get_document(second).file_size == 6
    assert reader.delete_document(first)
    assert reader.search("synthetic", document_id=first) == []
    assert reader.search("synthetic") == [result]
    assert reader.delete_document(second)
    assert reader.is_empty()


@pytest.mark.parametrize("database_schema", ["legacy"], indirect=True)
def test_upgrade_and_concurrent_unique_hash(database_schema, monkeypatch):
    store = VectorStore(TEST_OWNER, database_schema)
    assert store.get_document(1) is None
    with storage.connection() as db:
        row = db.execute(storage.sql.SQL(
            "SELECT file_type,content_hash,file_size,user_id FROM {} WHERE id=1"
        ).format(store.documents)).fetchone()
        assert row == ("pdf", None, None, None)
    monkeypatch.setattr(storage, "get_embedding", lambda _: np.ones(384))
    assert store.search("old", document_id=1) == []
    monkeypatch.setattr(storage, "get_embeddings", lambda _: np.ones((1, 384)))
    # Force both writers past the pre-check to exercise the database constraint.
    monkeypatch.setattr(store, "_exists", lambda _: False)
    def upload(name):
        try:
            return store.ingest([DocumentChunk("same", name, None, 0, 3)], b"same")
        except DuplicateDocument:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(upload, ["a.txt", "b.txt"]))
    assert results.count(None) == 1
    assert len(store.list_documents()) == 1 and store.get_document(1) is None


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
from uuid import UUID
store = VectorStore(UUID(int=1), schema)
app.dependency_overrides[routes.user_store] = lambda: store
llm.generate_from_prompt = lambda prompt: 'mocked generation [1]'
with TestClient(app) as client:
    if phase == 'write':
        assert store.is_empty()
        response = client.post('/upload', files={'file': ('synthetic.txt', b'Synthetic leave entitlement is 17 days.')})
        assert response.status_code == 200
        assert response.json() == {'message': 'Document indexed successfully'}
        assert client.post('/upload', files={'file': ('bad.pdf', b'broken')}).status_code == 400
    else:
        response = client.post('/ask', json={'question': 'How many leave days?'})
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {'answer', 'sources', 'citations', 'citation_status'}
        assert body['answer'] == 'mocked generation [1]'
        assert body['citations'][0]['excerpt'] == body['sources'][0]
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


@pytest.mark.integration
def test_multiple_uploads_real_retrieval(database_schema, monkeypatch):
    """Real API, MiniLM and pgvector, with only generation mocked."""
    if not os.getenv("KNOWVIA_TEST_MODEL_DIR"):
        pytest.skip("Opt in with a local MiniLM snapshot")
    from fastapi.testclient import TestClient
    from app.api import routes
    from app.core import llm
    from app.main import app

    store = VectorStore(TEST_OWNER, database_schema)
    monkeypatch.setitem(app.dependency_overrides, routes.user_store, lambda: store)
    monkeypatch.setattr(llm, "generate_from_prompt", lambda prompt: "synthetic answer [1]")
    with TestClient(app) as client:
        def upload(name, content):
            return client.post("/upload", files={"file": (name, content, "text/plain")})

        vacation = b"Staff receive 25 paid annual leave days per calendar year."
        security = b"Multi-factor authentication is mandatory for all corporate accounts."
        first = upload("policy.txt", vacation)
        second = upload("policy.txt", security)
        assert first.status_code == second.status_code == 200
        assert upload("copy.txt", vacation).status_code == 409
        one, two = first.headers["location"], second.headers["location"]
        documents = client.get("/documents").json()
        assert len(documents) == 2
        assert documents[0]["id"] == int(two.split("/")[-1])
        assert client.get(one).json() == documents[1]
        question = {"question": "Is multi-factor authentication mandatory?"}
        result = client.post("/ask", json=question)
        assert result.status_code == 200
        assert "authentication" in result.json()["sources"][0].lower()
        question["document_id"] = documents[1]["id"]
        assert result.json()["citations"][0]["document_id"] == documents[0]["id"]
        body = client.post("/ask", json=question).json()
        assert body["citations"][0]["document_id"] == question["document_id"]
        filtered = body["sources"]
        assert len(filtered) == 1 and "annual leave" in filtered[0].lower()
        assert client.delete(one).status_code == 204
        assert client.get(one).status_code == 404
        assert client.post("/ask", json=question).status_code == 404
        assert client.get(two).status_code == 200
