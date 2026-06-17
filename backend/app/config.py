"""
Centralized configuration for the DocuMind backend.

All runtime configuration is sourced from environment variables (or a `.env`
file) via pydantic-settings. This keeps secrets and environment-specific
values out of source code, which is required for production deployments.
"""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- General ---
    app_name: str = "DocuMind"
    environment: str = "development"
    log_level: str = "INFO"

    # --- Gemini API ---
    gemini_api_key: str
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "models/gemini-embedding-2"

    # --- RAG / chunking ---
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retriever_top_k: int = 4

    # --- Storage ---
    upload_dir: Path = Path("data/uploads")
    vector_store_dir: Path = Path("data/vector_store")
    max_file_size_mb: int = 25

    # --- API ---
    cors_origins: List[str] = ["*"]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (loaded once per process)."""
    return Settings()
