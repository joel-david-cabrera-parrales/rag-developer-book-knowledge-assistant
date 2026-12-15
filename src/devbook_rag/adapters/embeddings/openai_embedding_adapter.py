"""Adapter de embeddings basado en OpenAI.

Implementa :class:`devbook_rag.domain.ports.embeddings.EmbeddingPort`.
"""

from __future__ import annotations

from collections.abc import Sequence

from openai import APIError as OpenAIAPIError
from openai import OpenAI

from devbook_rag.config.settings import Settings
from devbook_rag.domain.ports import EmbeddingError

KNOWN_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbeddingAdapter:
    """Genera embeddings usando el modelo configurado en Settings de OpenAI."""

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self._settings = settings
        self._model = model or settings.openai_embedding_model
        self._client = client or OpenAI(api_key=settings.openai_api_key)

    @property
    def dimensions(self) -> int:
        """Dimensión de los vectores generados por el modelo."""
        if self._model in KNOWN_EMBEDDING_DIMENSIONS:
            return KNOWN_EMBEDDING_DIMENSIONS[self._model]
        raise EmbeddingError(
            f"Dimensión desconocida para el modelo de embeddings '{self._model}'. "
            "Añádalo a la tabla de dimensiones conocidas."
        )

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> Sequence[tuple[float, ...]]:
        """Genera embeddings para un lote de fragmentos."""
        try:
            response = self._client.embeddings.create(
                model=self._model,
                input=list(texts),
            )
            return tuple(tuple(item.embedding) for item in response.data)
        except OpenAIAPIError as exc:
            raise EmbeddingError(f"Error de la API de OpenAI al generar embeddings: {exc}") from exc

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Genera el embedding de una consulta del usuario."""
        try:
            response = self._client.embeddings.create(
                model=self._model,
                input=[text],
            )
            return tuple(response.data[0].embedding)
        except OpenAIAPIError as exc:
            raise EmbeddingError(
                f"Error de la API de OpenAI al generar embedding de consulta: {exc}"
            ) from exc
