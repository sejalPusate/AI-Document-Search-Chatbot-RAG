"""Actual MiniLM + parser/chunker with mocked storage or opt-in pgvector. No hosted generation."""
import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest
from conftest import TEST_OWNER

from app.core.embeddings import _get_model
from app.core.chunker import chunk_document
from app.core.parser import extract_text
from app.core.vector_store import VectorStore
from enterprise_fixture import QUESTIONS, write_policy_pdf


@pytest.mark.integration
def test_enterprise_semantic_retrieval(tmp_path, request, memory_store):
    if not os.getenv("KNOWVIA_TEST_MODEL_DIR"):
        pytest.skip("Opt in with KNOWVIA_TEST_MODEL_DIR after downloading MiniLM locally")
    local = Path(__file__).resolve().parents[1] / "data/models/all-MiniLM-L6-v2"
    assert Path(os.environ["KNOWVIA_TEST_MODEL_DIR"]).resolve() == local.resolve(), "Use the application local snapshot path for this retrieval test"
    assert local.is_dir(), "Place the MiniLM snapshot in backend/data/models/all-MiniLM-L6-v2"
    path = tmp_path / "synthetic_enterprise_policy.pdf"
    write_policy_pdf(path)
    model = _get_model()
    chunks = chunk_document(extract_text(path, "application/pdf", path.name),
                            tokenizer=model.tokenizer, max_sequence_length=model.max_seq_length)
    assert len(chunks) == 5
    store = (VectorStore(TEST_OWNER, request.getfixturevalue("database_schema"))
             if os.getenv("KNOWVIA_TEST_DATABASE") == "isolated" else memory_store)
    store.ingest(chunks, path.read_bytes())
    report = []
    for question, expected_page in QUESTIONS:
        results = store.search(question, 5)
        rank = next((i for i, r in enumerate(results, 1) if r.page_number == expected_page), None)
        report.append({"question": question, "expected_page": expected_page,
                       "expected_source_rank": rank, "results": [asdict(r) for r in results]})
    output = Path("tmp/semantic-retrieval-results.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Synthetic retrieval report:", output.resolve())
    for row in report:
        top = row["results"][0]
        print(f"{row['question']} | expected rank={row['expected_source_rank']} | page={top['page_number']} | score={top['similarity_score']:.6f}")
    assert all(row["expected_source_rank"] == 1 for row in report if row["expected_page"] is not None)
    assert len(report[-1]["results"]) == 5  # Nearest neighbors exist even for unrelated queries.
