import pytest
from pydantic import ValidationError

from app.config import Settings
from app.core.chunker import chunk_document, chunk_text
from app.models.documents import DocumentPage


def run(text, tokenizer, **kwargs):
    return chunk_text(text, tokenizer=tokenizer, max_sequence_length=256, **kwargs)


@pytest.mark.parametrize("length,expected", [(1, 1), (199, 1), (200, 1), (201, 2), (350, 2), (351, 3), (2000, 13)])
def test_windows_terminate_and_cover_input(tokenizer, length, expected):
    words = [f"w{i}" for i in range(length)]
    chunks = run(" ".join(words), tokenizer, chunk_size=200, chunk_overlap=50)
    assert len(chunks) == expected
    assert tokenizer.decode_calls == expected
    assert chunks[-1].content.split()[-1] == words[-1]
    assert {w for c in chunks for w in c.content.split()} == set(words)
    assert [c.chunk_index for c in chunks] == list(range(expected))
    assert all(c.token_count == len(c.content.split()) + 2 <= 202 for c in chunks)
    assert len({c.content for c in chunks}) == expected


def test_zero_overlap(tokenizer):
    words = [f"w{i}" for i in range(401)]
    chunks = run(" ".join(words), tokenizer, chunk_overlap=0)
    assert [len(c.content.split()) for c in chunks] == [200, 200, 1]
    assert [w for c in chunks for w in c.content.split()] == words


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (20, -1), (20, 20), (20, 21), (1.5, 0), (20, True)])
def test_invalid_windows(tokenizer, size, overlap):
    with pytest.raises(ValueError):
        run("text", tokenizer, chunk_size=size, chunk_overlap=overlap)


@pytest.mark.parametrize("text", ["", "  \n\t"])
def test_empty_text(tokenizer, text):
    assert run(text, tokenizer) == []


def test_special_token_budget(tokenizer):
    assert run(" ".join(["word"] * 254), tokenizer, chunk_size=254)[0].token_count == 256
    with pytest.raises(ValueError, match="special tokens"):
        run("text", tokenizer, chunk_size=255)


def test_tokenizer_limit_can_be_lower(tokenizer):
    tokenizer.model_max_length = 100
    with pytest.raises(ValueError, match="sequence limit 100"):
        run("text", tokenizer)


def test_model_limit_required_for_supplied_tokenizer(tokenizer):
    with pytest.raises(ValueError, match="max_sequence_length"):
        chunk_text("text", tokenizer=tokenizer)


def test_decoded_text_is_recounted(tokenizer):
    original_decode = tokenizer.decode
    tokenizer.decode = lambda tokens, **kw: original_decode(tokens, **kw) + " extra"
    chunks = run("one two three four five", tokenizer, chunk_size=4, chunk_overlap=0)
    assert len(chunks) == 2
    assert all(c.token_count <= 6 for c in chunks)


def test_adjustment_cannot_stall(tokenizer):
    tokenizer.decode = lambda tokens, **kw: " ".join(tokens) + " extra extra"
    with pytest.raises(ValueError, match="no progress"):
        run("one two three four five", tokenizer, chunk_size=4, chunk_overlap=3)


def test_pages_never_merge_and_indexes_are_global(tokenizer):
    pages = [DocumentPage("one two three", "policy.pdf", 1),
             DocumentPage("", "policy.pdf", 2), DocumentPage("four five", "policy.pdf", 3)]
    chunks = chunk_document(pages, tokenizer=tokenizer, max_sequence_length=256,
                            chunk_size=2, chunk_overlap=0)
    assert [c.page_number for c in chunks] == [1, 1, 3]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert all(c.filename == "policy.pdf" for c in chunks)


def test_configuration_defaults_and_zero_overlap(monkeypatch):
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)
    settings = Settings(_env_file=None)
    assert (settings.chunk_size, settings.chunk_overlap) == (200, 50)
    monkeypatch.setenv("CHUNK_OVERLAP", "0")
    assert Settings(_env_file=None).chunk_overlap == 0


@pytest.mark.parametrize("size,overlap", [(0, 0), (200, -1), (200, 200)])
def test_settings_reject_invalid_windows(size, overlap):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=size, chunk_overlap=overlap)


def test_lazy_model_supplies_tokenizer_and_effective_limit(monkeypatch, tokenizer):
    from types import SimpleNamespace
    from app.core import embeddings

    monkeypatch.setattr(embeddings, "_get_model", lambda: SimpleNamespace(
        tokenizer=tokenizer, max_seq_length=256))
    chunks = chunk_text("hello world")
    assert chunks[0].token_count == 4


def test_configured_zero_overlap(monkeypatch, tokenizer):
    from app.config import settings

    monkeypatch.setattr(settings, "chunk_size", 2)
    monkeypatch.setattr(settings, "chunk_overlap", 0)
    chunks = run("one two three four", tokenizer)
    assert [c.content for c in chunks] == ["one two", "three four"]
