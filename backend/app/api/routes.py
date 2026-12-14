"""RAG API: upload document, ask question."""

import asyncio
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import settings
from app.core.chunker import chunk_document
from app.core.embeddings import _get_model
from app.core.parser import extract_text
from app.core.vector_store import StorageError, vector_store
from app.models.schemas import AskRequest, AskResponse, UploadResponse

router = APIRouter()


def _process_upload(file_path: Path, content_type: str | None, filename: str) -> None:
    """Sync pipeline: extract text -> chunk -> embed -> persist in PostgreSQL."""
    pages = extract_text(file_path, content_type, filename)
    model = _get_model()
    chunks = chunk_document(
        pages, tokenizer=model.tokenizer, max_sequence_length=model.max_seq_length
    )
    if not chunks:
        raise ValueError("No chunks produced from the document.")
    vector_store.replace_chunks(chunks)


@router.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    """Accept a PDF or TXT file, extract text, chunk, embed, and store in PostgreSQL."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are allowed.",
        )

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e!s}") from e

    if not content:
        raise HTTPException(status_code=400, detail="File is empty.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        await asyncio.to_thread(
            _process_upload,
            tmp_path,
            file.content_type,
            file.filename or "document",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except StorageError:
        raise HTTPException(status_code=503, detail="Document storage unavailable.") from None
    except Exception:
        raise HTTPException(status_code=500, detail="Indexing failed.") from None
    finally:
        tmp_path.unlink(missing_ok=True)

    return UploadResponse(message="Document indexed successfully")


@router.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest) -> AskResponse:
    """Retrieve relevant chunks, generate an answer, return answer and sources."""
    from app.core.llm import LLMError, generate_answer, prepare_prompt

    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        sources = await asyncio.to_thread(vector_store.search, question, settings.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except StorageError:
        raise HTTPException(status_code=503, detail="Document storage unavailable.") from None
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="Semantic retrieval failed.") from exc
    if not sources:
        raise HTTPException(status_code=400, detail="No document indexed. Upload a PDF or TXT file first.")
    try:
        prompt = prepare_prompt(question, sources)
        source_texts = [chunk.content for chunk in prompt.chunks]
        answer = await asyncio.to_thread(generate_answer, question, list(prompt.chunks))
    except LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None

    return AskResponse(answer=answer, sources=source_texts)
