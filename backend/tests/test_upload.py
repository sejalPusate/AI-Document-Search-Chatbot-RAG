"""Real FastAPI and parser with fake storage, tokenizer, embeddings and LLM."""

from hashlib import sha256
from types import SimpleNamespace
import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.core import llm
from app.core.vector_store import StorageError
from test_parser import pdf_bytes


@pytest.fixture
def client(monkeypatch, tokenizer, memory_store):
    module = importlib.import_module("app.core.vector_store")
    store = memory_store
    monkeypatch.setitem(app.dependency_overrides, routes.user_store, lambda: store)
    monkeypatch.setattr(routes, "_get_model", lambda: SimpleNamespace(tokenizer=tokenizer, max_seq_length=256))
    monkeypatch.setattr(module, "get_embeddings", lambda texts: np.array([[1., i + 1.] + [0.] * 382 for i in range(len(texts))]))
    monkeypatch.setattr(module, "get_embedding", lambda text: np.array([1., 1.] + [0.] * 382))
    monkeypatch.setattr(llm, "generate_from_prompt", lambda prompt: "mock answer: policy [1]")
    with TestClient(app) as client:
        yield client, store


@pytest.mark.parametrize("filename,data,pages", [
    ("policy.pdf", pdf_bytes(["First page", "Second page"]), [1, 2]),
    ("notes.txt", b"Some policy text", [None]),
])
def test_upload_search_and_ask_contract(client, filename, data, pages):
    http, store = client
    response = http.post("/upload", files={"file": (filename, data)})
    assert response.status_code == 200, response.text
    chunks = store.search("policy")
    assert sorted(c.chunk_index for c in chunks) == list(range(len(pages)))
    assert {c.page_number for c in chunks} == set(pages)
    assert all(c.filename == filename and c.token_count > 0 for c in chunks)
    response = http.post("/ask", json={"question": "policy?"})
    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == [c.content for c in chunks]
    assert body["answer"].startswith("mock answer:")


@pytest.mark.parametrize("filename,data,message", [
    ("empty.txt", b"", "empty"), ("broken.pdf", b"invalid", "corrupted"),
    ("unsupported.csv", b"text", "Only PDF and TXT"),
    ("blank.pdf", pdf_bytes([""]), "no extractable text"),
])
def test_upload_errors_are_400(client, filename, data, message):
    http, store = client
    response = http.post("/upload", files={"file": (filename, data)})
    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert store.is_empty()


def test_failed_upload_preserves_previous_document(client, monkeypatch):
    http, store = client
    assert http.post("/upload", files={"file": ("old.txt", b"Old policy")}).status_code == 200
    module = importlib.import_module("app.core.vector_store")
    def fail(_):
        raise RuntimeError("Synthetic embedding failure")
    monkeypatch.setattr(module, "get_embeddings", fail)
    assert http.post("/upload", files={"file": ("new.txt", b"New policy")}).status_code == 500
    assert store.search("policy")[0].filename == "old.txt"


def test_retrieval_validation_error_is_400(client, monkeypatch):
    http, store = client
    assert http.post("/upload", files={"file": ("old.txt", b"Policy")}).status_code == 200
    def fail(*args):
        raise ValueError("Embedding input exceeds the effective token limit 256")
    monkeypatch.setattr(store, "search", fail)
    response = http.post("/ask", json={"question": "long query"})
    assert response.status_code == 400
    assert "token limit" in response.json()["detail"]


def test_empty_ask(client):
    http, _ = client
    result = http.post("/ask", json={"question": "policy?"})
    assert result.status_code == 400 and "No document" in result.json()["detail"]


def test_storage_errors_are_sanitized(client, monkeypatch):
    http, store = client
    def unavailable(*args):
        raise StorageError("private diagnostic")
    monkeypatch.setattr(store, "_insert", unavailable)
    monkeypatch.setattr(store, "search", unavailable)
    for result in (http.post("/upload", files={"file": ("x.txt", b"Example")}),
                   http.post("/ask", json={"question": "policy?"})):
        assert result.status_code == 503
        assert result.json() == {"detail": "Document storage unavailable."}


def test_document_management_and_filtering(client):
    http, store = client
    assert http.get("/documents").json() == []
    first = http.post("/upload", files={"file": ("same.txt", b"First policy")})
    second = http.post("/upload", files={"file": ("same.txt", b"Second policy")})
    assert first.json() == second.json() == {"message": "Document indexed successfully"}
    one, two = first.headers["location"], second.headers["location"]
    assert one != two
    metadata = http.get(one).json()
    assert metadata["file_size"] == len(b"First policy")
    assert metadata["content_hash"] == sha256(b"First policy").hexdigest()
    assert metadata["file_type"] == "txt" and metadata["filename"] == "same.txt"
    assert "content" not in metadata and "embedding" not in metadata
    assert http.get("/documents?limit=1&offset=1").json() == [metadata]
    assert http.get("/documents?limit=101").status_code == 422
    question = {"question": "policy"}
    assert http.post("/ask", json=question).json()["sources"] == ["First policy", "Second policy"]
    question["document_id"] = metadata["id"]
    assert http.post("/ask", json=question).json()["sources"] == ["First policy"]
    assert http.delete(one).status_code == 204
    assert http.delete(one).status_code == http.get(one).status_code == 404
    assert http.post("/ask", json=question).status_code == 404
    assert http.get("/documents").json() == [http.get(two).json()]
    assert http.post("/upload", files={"file": ("again.txt", b"First policy")}).status_code == 200


def test_duplicate_bytes_skip_embedding(client, monkeypatch):
    http, store = client
    assert http.post("/upload", files={"file": ("first.txt", b"policy")}).status_code == 200
    module = importlib.import_module("app.core.vector_store")
    monkeypatch.setattr(module, "get_embeddings", lambda _: pytest.fail("duplicate embedding"))
    assert http.post("/upload", files={"file": ("renamed.txt", b"policy")}).status_code == 409
    assert len(store.list_documents()) == 1


@pytest.mark.parametrize("bad", [0, -1, True, "2", 2**63])
def test_invalid_document_filter(client, bad):
    http, _ = client
    assert http.post("/ask", json={"question": "policy", "document_id": bad}).status_code == 422


def test_file_size_boundary_and_type(client, monkeypatch):
    http, store = client
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 12)
    assert http.post("/upload", files={"file": ("a.txt", b"a" * 12)}).status_code == 200
    assert http.post("/upload", files={"file": ("b.txt", b"b" * 13)}).status_code == 413
    assert http.post("/upload", files={"file": ("c.txt", b"%PDF-1.7")}).status_code == 400
    assert http.post("/upload", files={"file": ("b.txt", b"b" * (6 * 1024**2))}).status_code == 413
    assert len(store.list_documents()) == 1
