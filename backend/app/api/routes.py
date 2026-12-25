"""RAG API: upload document, ask question."""

import asyncio
import tempfile
from typing import Annotated
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Path as PathParam, Query, Response, UploadFile

from app.config import settings
from app.core import history
from app.core.chunker import chunk_document
from app.core.embeddings import _get_model
from app.core.parser import extract_text
from app.core.vector_store import DuplicateDocument, StorageError, VectorStore
from app.api.auth import Authenticated
from app.models.documents import DocumentMetadata
from app.models.schemas import AskRequest, AskResponse, UploadResponse

router = APIRouter()
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def user_store(user: Authenticated) -> VectorStore:
    return VectorStore(user.id)


Store = Annotated[VectorStore, Depends(user_store)]


def _process_upload(vector_store: VectorStore, content: bytes, content_type: str | None, filename: str) -> int:
    """Keep temporary file I/O, hashing, embedding and database work off the event loop."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / ("upload" + Path(filename).suffix.lower())
        path.write_bytes(content)
        pages = extract_text(path, content_type, filename)
    model = _get_model()
    chunks = chunk_document(
        pages, tokenizer=model.tokenizer, max_sequence_length=model.max_seq_length
    )
    if not chunks:
        raise ValueError("No chunks produced from the document.")
    return vector_store.ingest(chunks, content)


@router.post("/upload", response_model=UploadResponse)
async def upload(response: Response, vector_store: Store, file: UploadFile = File(...)) -> UploadResponse:
    """Accept a PDF or TXT file, extract text, chunk, embed, and store in PostgreSQL."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are allowed.",
        )

    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds the 5 MiB limit.")
    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
    except Exception as e:
        raise HTTPException(status_code=400, detail="Failed to read file.") from e

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds the 5 MiB limit.")
    if suffix == ".txt" and content.startswith(b"%PDF-"):
        raise HTTPException(400, "Use the PDF extension for PDF documents.")
    if not content:
        raise HTTPException(status_code=400, detail="File is empty.")

    try:
        document_id = await asyncio.to_thread(
            _process_upload, vector_store, content, file.content_type, file.filename or "document"
        )
    except DuplicateDocument:
        raise HTTPException(status_code=409, detail="Document already indexed.") from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except StorageError:
        raise HTTPException(status_code=503, detail="Document storage unavailable.") from None
    except Exception:
        raise HTTPException(status_code=500, detail="Indexing failed.") from None
    response.headers["Location"] = f"/documents/{document_id}"
    return UploadResponse(message="Document indexed successfully")


@router.get("/documents")
def list_documents(vector_store: Store, limit: int = Query(50, ge=1, le=100),
                   offset: int = Query(0, ge=0, le=2**63 - 1)) -> list[DocumentMetadata]:
    try:
        return vector_store.list_documents(limit, offset)
    except StorageError:
        raise HTTPException(503, "Document storage unavailable.") from None


@router.get("/documents/{document_id}")
def get_document(vector_store: Store, document_id: int = PathParam(gt=0, le=2**63 - 1)) -> DocumentMetadata:
    try:
        document = vector_store.get_document(document_id)
    except StorageError:
        raise HTTPException(503, "Document storage unavailable.") from None
    if document is None:
        raise HTTPException(404, "Document not found.")
    return document


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(vector_store: Store, document_id: int = PathParam(gt=0, le=2**63 - 1)) -> Response:
    try:
        deleted = vector_store.delete_document(document_id)
    except StorageError:
        raise HTTPException(503, "Document storage unavailable.") from None
    if not deleted:
        raise HTTPException(404, "Document not found.")
    return Response(status_code=204)


@router.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest, vector_store: Store) -> AskResponse:
    """Retrieve relevant chunks, generate an answer, return answer and sources."""
    question = body.question.strip()
    if not question or "\x00" in question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    return await asyncio.to_thread(_answer, body, vector_store, question)


def _answer(body: AskRequest, vector_store: VectorStore, question: str) -> AskResponse:
    turn = history.reserve(vector_store.user_id, body) if body.conversation_id else None
    if isinstance(turn, AskResponse):
        return turn
    try:
        result, evidence = _generate(body, vector_store, question, turn.hints if turn else [])
        if turn:
            history.complete(turn, body, result, evidence)
        return result
    except Exception:
        if turn:
            history.release(turn)
        raise


def _search_query(question: str, hints: list[str]) -> str:
    """Drop the oldest hints first. A valid standalone query must still fit MiniLM."""
    if hints:
        model = _get_model()
        limit = min(model.max_seq_length, model.tokenizer.model_max_length)
        for start in range(len(hints)):
            query = " ".join([question, *hints[start:]])
            if len(model.tokenizer.encode(query, add_special_tokens=True, truncation=False)) <= limit:
                return query
    return question


def _generate(body: AskRequest, vector_store: VectorStore, question: str,
              hints: list[str]) -> tuple[AskResponse, set[int]]:
    from app.core.llm import LLMError, cited_response, generate_from_prompt, prepare_prompt

    try:
        query = _search_query(question, hints)
        sources = vector_store.search(query, settings.top_k, body.document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except StorageError:
        raise HTTPException(status_code=503, detail="Document storage unavailable.") from None
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="Semantic retrieval failed.") from exc
    if not sources and body.document_id is not None:
        raise HTTPException(404, "Document not found.")
    if not sources:
        raise HTTPException(status_code=400, detail="No document indexed. Upload a PDF or TXT file first.")
    try:
        prompt = prepare_prompt(question, sources, hints)
        answer = generate_from_prompt(prompt)
    except LLMError as exc:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        raise HTTPException(status_code=exc.status_code, detail=str(exc), headers=headers) from None

    return cited_response(answer, prompt), {source.document_id for source in sources} if body.conversation_id else set()
