"""Application configuration from environment variables."""

from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings


def _env_path() -> Path:
    """Resolve .env from project root (parent of backend)."""
    return Path(__file__).resolve().parent.parent.parent / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment."""

    jwt_secret: SecretStr = SecretStr("")
    access_ttl_seconds: int = Field(default=900, ge=1, le=3600)
    refresh_ttl_seconds: int = Field(default=604800, ge=60, le=2592000)
    frontend_origin: str = "http://localhost:3000"
    database_url: SecretStr = SecretStr("")
    database_ssl_root_cert: str = ""
    hf_token: SecretStr = SecretStr("")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openrouter_api_key: SecretStr = SecretStr("")
    llm_provider: str = "openrouter"
    llm_model: str = "liquid/lfm-3-1.7b:free"
    llm_enabled: bool = False
    llm_endpoint: str = "https://openrouter.ai/api/v1/chat/completions"
    llm_temperature: float = Field(default=0, ge=0, le=2, allow_inf_nan=False)
    llm_timeout_seconds: float = Field(default=60, gt=0, le=300, allow_inf_nan=False)
    llm_max_output_tokens: int = Field(default=2048, gt=0, le=8192)
    llm_context_max_bytes: int = Field(default=12000, ge=1024)
    llm_max_retries: int = Field(default=2, ge=0, le=3)
    llm_retry_base_seconds: float = Field(default=1, gt=0, le=10, allow_inf_nan=False)
    llm_retry_max_seconds: float = Field(default=10, gt=0, le=60, allow_inf_nan=False)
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
