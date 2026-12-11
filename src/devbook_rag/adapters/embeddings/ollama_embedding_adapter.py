"""Adapter de embeddings basado en Ollama.

Implementa :class:`devbook_rag.domain.ports.embeddings.EmbeddingPort`.
"""

from __future__ import annotations

from collections.abc import Sequence

import ollama

from devbook_rag.config.settings import Settings
from devbook_rag.domain.ports import EmbeddingError


class OllamaEmbeddingAdapter:
    """Genera embeddings usando un modelo de Ollama."""

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        host: str | None = None,
    ) -> None:
        self._settings = settings
        self._model = model or settings.ollama_embedding_model
        self._host = host or settings.ollama_host
        self._client = ollama.Client(host=self._host)

    @property
    def dimensions(self) -> int:
        """Dimensión de los vectores generados por el modelo."""
        if self._model == "nomic-embed-text":
            return 768
        if self._model == "mxbai-embed-large":
            return 1024
        if self._model == "all-minilm":
            return 384
        return 768

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> Sequence[tuple[float, ...]]:
        """Genera embeddings para un lote de fragmentos."""
        try:
            vectors: list[tuple[float, ...]] = []
            for text in texts:
                response = self._client.embeddings(
                    model=self._model,
                    prompt=text,
                )
                vectors.append(tuple(response["embedding"]))
            return tuple(vectors)
        except ollama.ResponseError as exc:
            raise EmbeddingError(f"Error de Ollama al generar embeddings: {exc}") from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Error inesperado con Ollama al generar embeddings: {exc}"
            ) from exc

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Genera el embedding de una consulta del usuario."""
        try:
            response = self._client.embeddings(
                model=self._model,
                prompt=text,
            )
            return tuple(response["embedding"])
        except ollama.ResponseError as exc:
            raise EmbeddingError(
                f"Error de Ollama al generar embedding de consulta: {exc}"
            ) from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Error inesperado con Ollama al generar embedding de consulta: {exc}"
            ) from exc
