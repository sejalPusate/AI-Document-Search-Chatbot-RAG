"""Real FastAPI and parser with fake storage, tokenizer, embeddings and LLM."""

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
    monkeypatch.setattr(routes, "vector_store", store)
    monkeypatch.setattr(routes, "_get_model", lambda: SimpleNamespace(tokenizer=tokenizer, max_seq_length=256))
    monkeypatch.setattr(module, "get_embeddings", lambda texts: np.array([[1., i + 1.] + [0.] * 382 for i in range(len(texts))]))
    monkeypatch.setattr(module, "get_embedding", lambda text: np.array([1., 1.] + [0.] * 382))
    monkeypatch.setattr(llm, "generate_answer", lambda question, chunks: "mock answer: " + "\n".join(c.content for c in chunks))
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
    monkeypatch.setattr(store, "_replace", unavailable)
    monkeypatch.setattr(store, "search", unavailable)
    for result in (http.post("/upload", files={"file": ("x.txt", b"Example")}),
                   http.post("/ask", json={"question": "policy?"})):
        assert result.status_code == 503
        assert result.json() == {"detail": "Document storage unavailable."}
