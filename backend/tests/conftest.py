"""Offline tokenizer double; no pretrained model or network is used."""

import pytest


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
