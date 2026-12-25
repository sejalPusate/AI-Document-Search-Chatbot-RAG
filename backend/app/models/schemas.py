"""Pydantic schemas for API request/response bodies."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response after successful document upload and indexing."""

    message: str = Field(..., examples=["Document indexed successfully"])


class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""

    question: str = Field(..., min_length=1, description="User question")
    conversation_id: UUID | None = None
    request_id: UUID | None = None
    document_id: int | None = Field(default=None, strict=True, gt=0, le=2**63 - 1)


class Citation(BaseModel):
    """One referenced prompt passage. Similarity measures retrieval, not truth."""

    citation_id: int = Field(ge=1, description="One-based index in this response source list")
    document_id: int
    filename: str
    page_number: int | None
    chunk_index: int
    excerpt: str = Field(description="Exact passage supplied to the model")
    similarity_score: float


class AskResponse(BaseModel):
    """Invalid references withhold the entire completion. Cited means the references
    resolve to supplied passages, without independently checking factual accuracy.
    """

    answer: str = Field(..., description="Generated answer based on retrieved context")
    sources: list[str] = Field(..., description="Retrieved text chunks used as context")
    citations: list[Citation] = Field(description="Referenced passages in first-use order, without repeats")
    citation_status: Literal["cited", "insufficient", "missing", "malformed", "unsupported"]
