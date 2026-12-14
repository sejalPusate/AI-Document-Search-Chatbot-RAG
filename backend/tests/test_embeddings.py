from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from app.core import embeddings
from app.config import settings


@pytest.fixture
def model(monkeypatch, tokenizer):
    calls = []
    def encode(texts, **kwargs):
        calls.append((texts, kwargs))
        return np.ones((len(texts), 384))
    model = SimpleNamespace(tokenizer=tokenizer, max_seq_length=256, encode=encode, calls=calls)
    monkeypatch.setattr(embeddings, "_get_model", lambda: model)
    return model


def test_batches_and_shared_preprocessing(model, monkeypatch):
    monkeypatch.setattr(settings, "embedding_batch_size", 2)
    result = embeddings.get_embeddings([" one ", "two", "three", "four", "five"])
    assert result.shape == (5,384) and result.dtype == np.float32
    assert [len(c[0]) for c in model.calls] == [2,2,1]
    assert model.calls[0][0][0] == "one"
    np.testing.assert_array_equal(embeddings.get_embedding(" one "), result[0])
    assert model.calls[-1][0] == ["one"]


def test_empty_input_without_model(monkeypatch):
    monkeypatch.setattr(embeddings, "_get_model", lambda: pytest.fail("must not load model"))
    assert embeddings.get_embeddings([]).shape == (0,384)


@pytest.mark.parametrize("texts", [None, "hello", [""], [" "], [None], [3]])
def test_invalid_inputs(texts):
    with pytest.raises(ValueError):
        embeddings.get_embeddings(texts)


def test_no_truncation(model):
    with pytest.raises(ValueError, match="token limit"):
        embeddings.get_embeddings(["word " * 255])
    assert not model.calls
    assert embeddings.get_embeddings(["word " * 254]).shape == (1,384)


@pytest.mark.parametrize("bad", [np.ones((1,383)), np.ones((2,384)),
    np.full((1,384), np.nan), np.zeros((1,384))])
def test_invalid_model_output(model, bad):
    model.encode = lambda *args, **kwargs: bad
    with pytest.raises(ValueError):
        embeddings.get_embeddings(["hello"])


def test_inference_failure(model):
    def fail(*args, **kwargs):
        raise OSError("simulated")
    model.encode = fail
    with pytest.raises(RuntimeError, match="generation failed"):
        embeddings.get_embeddings(["hello"])


def test_model_load_failure(monkeypatch):
    def fail():
        raise OSError("simulated")
    monkeypatch.setattr(embeddings, "_get_model", fail)
    with pytest.raises(RuntimeError, match="could not be loaded"):
        embeddings.get_embeddings(["hello"])


def test_model_loaded_once_across_threads(monkeypatch):
    calls = []
    instance = object()
    def factory(*args, **kwargs):
        calls.append(args)
        return instance
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory))
    embeddings._load_model.cache_clear()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            models = list(pool.map(lambda _: embeddings._get_model(), range(12)))
        assert all(m is instance for m in models)
        assert len(calls) == 1
    finally:
        embeddings._load_model.cache_clear()


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_batch_size(model, monkeypatch, size):
    monkeypatch.setattr(settings, "embedding_batch_size", size)
    with pytest.raises(ValueError, match="batch_size"):
        embeddings.get_embeddings(["hello"])
