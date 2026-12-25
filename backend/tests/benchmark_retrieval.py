"""Explicit pytest entry point, outside normal test discovery."""
import json
from pathlib import Path
from time import perf_counter_ns

import fitz
import pytest
from conftest import TEST_OWNER

from app.api.routes import _process_upload
from app.config import settings
from app.core.vector_store import VectorStore
from evaluation.dataset import LOCAL, load_dataset
from evaluation.metrics import render_summary, score, summarize

OUTPUT = Path(__file__).resolve().parents[1] / "evaluation"


def write_report(rows: list[dict], documents: dict[str, list[str]]) -> None:
    groups = {"all": summarize(rows)}
    for category in sorted({r["category"] for r in rows}):
        groups[category] = summarize([r for r in rows if r["category"] == category])
    data = {"model": settings.embedding_model, "k": 5, "documents": documents,
            "summary": groups, "results": rows}
    (LOCAL / "latest.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (LOCAL / "latest.md").write_text(render_summary(groups), encoding="utf-8")


@pytest.mark.database
@pytest.mark.integration
def test_benchmark(database_schema: str) -> None:
    assert database_schema.startswith("knowvia_test_")
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert (OUTPUT.parent / "data/models/all-MiniLM-L6-v2").is_dir()
    dataset = load_dataset()
    documents = dataset.documents
    pdf_dir = LOCAL / "pdfs"
    pdf_dir.mkdir(exist_ok=True)
    store = VectorStore(TEST_OWNER, database_schema)
    for index, (filename, passages) in enumerate(documents.items(), 1):
        with fitz.open() as pdf:
            for passage in passages:
                page = pdf.new_page()
                assert page.insert_textbox(fitz.Rect(50, 50, 540, 700), passage) >= 0
            content = pdf.tobytes()
            (pdf_dir / f"{index:03}.pdf").write_bytes(content)
            _process_upload(store, content, "application/pdf", filename)

    store.search(dataset.warmup, 5)
    rows = []
    for case in dataset.cases:
        start = perf_counter_ns()
        hits = store.search(case.question, 5)
        elapsed = (perf_counter_ns() - start) / 1e6
        assert len(hits) == 5
        ranked = [(hit.filename, hit.page_number) for hit in hits]
        rows.append({
            "category": case.category, "question": case.question, "expected_answer": case.answer,
            "expected_evidence": [{"filename": f, "page": p, "text": documents[f][p - 1]}
                                  for f, p in case.pages],
            "missing": [f"{f} p.{p}" for f, p in case.pages if (f, p) not in ranked],
            "hits": [{"filename": h.filename, "page": h.page_number, "chunk": h.chunk_index,
                      "similarity": h.similarity_score} for h in hits],
            "score": score(set(case.pages), ranked), "latency_ms": elapsed,
        })
    write_report(rows, documents)
