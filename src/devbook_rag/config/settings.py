"""Configuración de la aplicación cargada desde variables de entorno."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Parámetros configurables vía variables de entorno (.env).

    Los valores por defecto coinciden con los documentados en
    ``.env.example`` y ``README.md``.
    """

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    # Proveedor de IA
    llm_provider: Literal["openai", "ollama"] = "openai"
    ollama_host: str = "http://localhost:11434"

    # OpenAI
    openai_api_key: str | None = None

    @field_validator("openai_api_key")
    @classmethod
    def _validate_openai_api_key(cls, value: str | None, info) -> str | None:
        """Valida que la clave de OpenAI exista si el proveedor es OpenAI."""
        if info.data.get("llm_provider") == "openai" and not value:
            raise ValueError(
                "OPENAI_API_KEY es obligatoria cuando LLM_PROVIDER=openai. "
                "Configúrala en .env o cambia a LLM_PROVIDER=ollama."
            )
        return value

    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Ollama
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_chat_model: str = "llama3.1:8b"

    # Ingesta
    chunk_size_tokens: int = 600
    chunk_overlap_ratio: float = 0.10
    book_exclude_pages: str = ""  # "1-8,12" o vacío
    book_id: str | None = None
    book_pdf_path: str | None = None
    book_title: str | None = None

    # Recuperación
    retrieval_top_k: int = 4
    min_relevance_score: float = 0.35

    # Generación
    llm_temperature: float = 0.0
    llm_max_output_tokens: int = 1024

    # Vector store
    qdrant_collection: str = "devbook_chunks"
    qdrant_path: str = "data/qdrant"

    # Respuesta
    abstention_message: str = "Esta información no se encuentra en el libro proporcionado"

    # Citas
    citation_mode: Literal["used", "retrieved"] = "used"
    citation_max_sources: int = Field(default=5, ge=1)
    citation_score_ratio: float = Field(default=0.85, gt=0.0, le=1.0)

    # Aplicación
    app_env: str = "local"
    log_level: str = "INFO"
