"""Opt-in real MiniLM test using an existing local model directory only."""

import os
from pathlib import Path

import pytest

from app.core.chunker import chunk_text


@pytest.mark.integration
def test_real_minilm_token_limits():
    directory = os.getenv("KNOWVIA_TEST_MODEL_DIR")
    if not directory:
        pytest.skip("Set KNOWVIA_TEST_MODEL_DIR to a local all-MiniLM-L6-v2 snapshot")
    assert Path(directory).is_dir(), "Model directory must exist locally"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(directory, local_files_only=True)
    text = "Enterprise knowledge includes policies, caf? expenses and internationalization. " * 100
    chunks = chunk_text(text, tokenizer=model.tokenizer, max_sequence_length=model.max_seq_length)
    assert len(chunks) > 1
    for chunk in chunks:
        count = len(model.tokenizer.encode(chunk.content, add_special_tokens=True, truncation=False))
        assert chunk.token_count == count <= model.max_seq_length
    assert model.encode([chunk.content for chunk in chunks]).shape == (len(chunks), 384)
