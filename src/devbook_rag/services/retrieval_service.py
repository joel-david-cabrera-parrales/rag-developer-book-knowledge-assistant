"""Servicio de recuperación semántica.

Orquesta el flujo: consulta → embedding → búsqueda en vector store.
Depende únicamente de los puertos del dominio.
"""

from __future__ import annotations

from collections.abc import Sequence

from devbook_rag.config.settings import Settings
from devbook_rag.domain.entities import RetrievedChunk
from devbook_rag.domain.ports import EmbeddingPort, VectorStorePort


class RetrievalService:
    """Busca fragmentos relevantes para una consulta del usuario.

    Responsabilidades (RF05):
    - Vectorizar la consulta del usuario.
    - Retornar los k fragmentos más cercanos semánticamente.
    - Soportar filtrado por libro (preparado para Fase 2).
    """

    def __init__(
        self,
        vector_store: VectorStorePort,
        embedding: EmbeddingPort,
        settings: Settings,
    ) -> None:
        self._vector_store = vector_store
        self._embedding = embedding
        self._settings = settings

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        book_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Busca fragmentos relevantes para la consulta.

        Args:
            query: Texto de la consulta del usuario.
            top_k: Número máximo de fragmentos a retornar.
            book_id: Si se indica, restringe la búsqueda a ese libro.

        Returns:
            Lista de fragmentos recuperados ordenados por similitud.
        """
        effective_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        query_vector = self._embedding.embed_query(query)
        return list(
            self._vector_store.search(
                query_vector,
                top_k=effective_top_k,
                book_id=book_id,
            )
        )

    def best_score(self, retrieved: Sequence[RetrievedChunk]) -> float:
        """Devuelve la puntuación más alta de una lista de resultados."""
        return max((r.score for r in retrieved), default=0.0)
