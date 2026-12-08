"""Application configuration from environment variables."""

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings


def _env_path() -> Path:
    """Resolve .env from project root (parent of backend)."""
    return Path(__file__).resolve().parent.parent.parent / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment."""

    hf_token: str = ""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    chunk_size: int = Field(default=200, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    embedding_batch_size: int = Field(default=32, gt=0)
    top_k: int = Field(default=3, gt=0)

    @model_validator(mode="after")
    def validate_chunk_window(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        return self

    model_config = {"env_file": _env_path(), "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
