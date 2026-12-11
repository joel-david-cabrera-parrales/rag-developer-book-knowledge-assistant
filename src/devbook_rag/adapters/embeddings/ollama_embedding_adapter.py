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
        """Dimensión de los vectores generados por el modelo.

        Nota: Ollama no expende una API fiable para consultar la dimensión
        de un modelo de embeddings. El valor se infiere del nombre del modelo
        y, si es desconocido, se levanta un error en vez de devolver un valor
        silencioso que podría corromper el índice.
        """
        known: dict[str, int] = {
            "nomic-embed-text": 768,
            "nomic-embed-text:v1.5": 768,
            "mxbai-embed-large": 1024,
            "all-minilm": 384,
        }
        if self._model in known:
            return known[self._model]
        raise EmbeddingError(
            f"Dimensión desconocida para el modelo de embeddings '{self._model}'. "
            "Especifica un modelo conocido o añádelo a la tabla de dimensiones."
        )

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> Sequence[tuple[float, ...]]:
        """Genera embeddings para un lote de fragmentos en una sola petición."""
        try:
            response = self._client.embed(
                model=self._model,
                input=list(texts),
            )
            return tuple(tuple(item) for item in response["embeddings"])
        except ollama.ResponseError as exc:
            raise EmbeddingError(f"Error de Ollama al generar embeddings: {exc}") from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Error inesperado con Ollama al generar embeddings: {exc}"
            ) from exc

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Genera el embedding de una consulta del usuario."""
        try:
            response = self._client.embed(
                model=self._model,
                input=[text],
            )
            return tuple(response["embeddings"][0])
        except ollama.ResponseError as exc:
            raise EmbeddingError(
                f"Error de Ollama al generar embedding de consulta: {exc}"
            ) from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Error inesperado con Ollama al generar embedding de consulta: {exc}"
            ) from exc
