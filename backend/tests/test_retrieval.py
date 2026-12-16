"""Deterministic vectors with a fake SQL boundary; no model downloads or LLM calls."""
import importlib
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
from conftest import TEST_OWNER

from app.core.vector_store import _normalize
from app.models.documents import DocumentChunk

store_module = importlib.import_module("app.core.vector_store")


def vector(x=1., y=0.):
    return np.array([x, y] + [0.] * 382, dtype=np.float32)


def chunk(content="first", index=0):
    return DocumentChunk(content, "policy.pdf", index + 1, index, 3)


@pytest.fixture
def store(monkeypatch, memory_store):
    monkeypatch.setattr(store_module, "get_embeddings", lambda texts: np.array([vector() for _ in texts]))
    monkeypatch.setattr(store_module, "get_embedding", lambda text: vector())
    return memory_store


def ingest(store, records):
    return store.ingest(records, repr(records).encode())


def test_normalization():
    result = _normalize(np.array([vector(3, 4), vector(-5, 0)]))
    assert result.dtype == np.float32 and result.flags.c_contiguous
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1, 1])
    np.testing.assert_allclose(result[0, :2], [.6, .8])


@pytest.mark.parametrize("bad", [np.zeros((1, 384)), np.ones((1, 383)),
    np.full((1, 384), np.nan), np.full((1, 384), np.inf), np.ones(384)])
def test_invalid_vectors(bad):
    with pytest.raises(ValueError):
        _normalize(bad)


def test_cosine_ranking_and_metadata(store, monkeypatch):
    monkeypatch.setattr(store_module, "get_embeddings", lambda texts: np.array([
        vector(-1), vector(3, 4), vector(10)]))
    records = [chunk("opposite", 0), chunk("partial", 1), chunk("exact", 2)]
    ingest(store, records)
    results = store.search(" query ", 10)
    assert [r.content for r in results] == ["exact", "partial", "opposite"]
    np.testing.assert_allclose([r.similarity_score for r in results], [1, .6, -1])
    assert (results[0].filename, results[0].page_number, results[0].chunk_index, results[0].token_count) == ("policy.pdf", 3, 2, 3)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "3"])
def test_invalid_k_even_when_empty(store, k):
    with pytest.raises(ValueError, match="top_k"):
        store.search("query", k)


@pytest.mark.parametrize("query", ["", "  ", None, 42])
def test_invalid_question(store, query):
    with pytest.raises(ValueError, match="Question"):
        store.search(query)


def test_empty_store_does_not_embed(store, monkeypatch):
    monkeypatch.setattr(store_module, "get_embedding", lambda _: pytest.fail("must not embed"))
    assert store.search("query") == []


@pytest.mark.parametrize("failure", ["exception", "count", "zero", "database"])
def test_failed_ingestion_preserves_index(store, monkeypatch, failure):
    ingest(store, [chunk("old")])
    def fail(*args):
        raise RuntimeError("simulated")
    if failure == "exception":
        monkeypatch.setattr(store_module, "get_embeddings", fail)
    elif failure == "count":
        monkeypatch.setattr(store_module, "get_embeddings", lambda _: np.array([vector(), vector()]))
    elif failure == "zero":
        monkeypatch.setattr(store_module, "get_embeddings", lambda _: np.zeros((1,384)))
    else:
        monkeypatch.setattr(store, "_insert", fail)
    with pytest.raises((ValueError, RuntimeError)):
        ingest(store, [chunk("new")])
    assert store.search("query")[0].content == "old"


def test_empty_ingestion_rejected(store):
    ingest(store, [chunk()])
    with pytest.raises(ValueError):
        ingest(store, [])
    assert not store.is_empty()


def test_reader_sees_complete_snapshot_at_sql_query(store, monkeypatch):
    ingest(store, [chunk("old", 8)])
    entered, release = Event(), Event()
    def delayed_query(_):
        entered.set()
        assert release.wait(5)
        return vector()
    monkeypatch.setattr(store_module, "get_embedding", delayed_query)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(store.search, "query")
        try:
            assert entered.wait(5)
            ingest(store, [chunk("new", 2), chunk("second", 3)])
        finally:
            release.set()
        result = future.result(timeout=5)
    assert [(r.content, r.page_number) for r in result] == [("old", 9), ("new", 3), ("second", 4)]
    assert len(store.search("query")) == 3


def test_reads_during_index_build(store, monkeypatch):
    ingest(store, [chunk("old")])
    entered, release = Event(), Event()
    def delayed_encode(texts):
        entered.set()
        assert release.wait(5)
        return np.array([vector() for _ in texts])
    monkeypatch.setattr(store_module, "get_embeddings", delayed_encode)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(ingest, store, [chunk("new")])
        try:
            assert entered.wait(5)
            assert store.search("query")[0].content == "old"
        finally:
            release.set()
        future.result(timeout=5)
    assert [r.content for r in store.search("query")] == ["old", "new"]


@pytest.mark.parametrize("bad", [np.ones(383), np.full(384, np.nan), np.zeros(384), np.ones((1,384))])
def test_invalid_query_vectors(store, monkeypatch, bad):
    ingest(store, [chunk()])
    monkeypatch.setattr(store_module, "get_embedding", lambda _: bad)
    with pytest.raises(ValueError):
        store.search("query")


def test_mixed_filenames_rejected(store):
    with pytest.raises(ValueError, match="filename"):
        ingest(store, [chunk(), DocumentChunk("other", "other.txt", None, 1, 2)])
    assert store.is_empty()


def test_missing_database_url_fails_closed(monkeypatch):
    from pydantic import SecretStr
    monkeypatch.setattr(store_module.settings, "database_url", SecretStr(""))
    monkeypatch.setattr(store_module.psycopg, "connect", lambda *a, **kw: pytest.fail("unexpected network"))
    with pytest.raises(store_module.StorageError, match="not configured"):
        store_module.VectorStore(TEST_OWNER).is_empty()


def test_connection_enforces_tls_and_redacts_errors(monkeypatch):
    from pydantic import SecretStr
    monkeypatch.setattr(store_module.settings, "database_url", SecretStr("synthetic"))
    def broken(*args, **kwargs):
        assert kwargs["sslmode"] == "verify-full"
        assert kwargs["sslrootcert"] and kwargs["connect_timeout"] > 0
        raise store_module.psycopg.OperationalError("private diagnostic")
    monkeypatch.setattr(store_module.psycopg, "connect", broken)
    with pytest.raises(store_module.StorageError) as caught:
        store_module.VectorStore(TEST_OWNER).is_empty()
    assert "private" not in str(caught.value)
