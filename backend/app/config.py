"""Application configuration from environment variables."""

import os
from pathlib import Path

from pydantic_settings import BaseSettings


def _env_path() -> Path:
    """Resolve .env from project root (parent of backend)."""
    return Path(__file__).resolve().parent.parent.parent / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment."""

    hf_token: str = ""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 3

    model_config = {"env_file": _env_path(), "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
