"""Pydantic schemas for API request/response bodies."""

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response after successful document upload and indexing."""

    message: str = Field(..., example="Document indexed successfully")


class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""

    question: str = Field(..., min_length=1, description="User question")


class AskResponse(BaseModel):
    """Response from the /ask endpoint with answer and source chunks."""

    answer: str = Field(..., description="Generated answer based on retrieved context")
    sources: list[str] = Field(..., description="Retrieved text chunks used as context")
