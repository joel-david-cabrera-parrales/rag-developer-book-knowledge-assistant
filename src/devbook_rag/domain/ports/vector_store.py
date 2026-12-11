"""Contrato (puerto) para el almacenamiento y búsqueda de vectores."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from devbook_rag.domain.entities import EmbeddedChunk, RetrievedChunk


class VectorStoreError(Exception):
    """Error al operar sobre el almacén vectorial."""


@runtime_checkable
class VectorStorePort(Protocol):
    """Puerto de persistencia y búsqueda semántica de fragmentos.

    El adapter decide la tecnología concreta (Qdrant embebido, Qdrant en
    Docker, etc.) sin que el dominio cambie.
    """

    def ensure_collection(self, *, dimensions: int, distance: str = "cosine") -> None:
        """Crea la colección si no existe, verificando la dimensión.

        Args:
            dimensions: Dimensión de los vectores a almacenar.
            distance: Métrica de distancia a usar por el motor.

        Raises:
            VectorStoreError: Si la colección existente es incompatible.
        """
        ...

    def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        """Inserta o actualiza fragmentos con sus vectores.

        Args:
            chunks: Fragmentos ya vectorizados.

        Raises:
            VectorStoreError: Si la escritura falla.
        """
        ...

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        book_id: str | None = None,
    ) -> Sequence[RetrievedChunk]:
        """Devuelve los fragmentos más cercanos al vector de consulta.

        Args:
            query_vector: Vector de la consulta del usuario.
            top_k: Número máximo de fragmentos a recuperar.
            book_id: Si se indica, restringe la búsqueda a ese libro
                (preparado para la Fase 2 multi-libro).

        Returns:
            Fragmentos ordenados por similitud descendente.

        Raises:
            VectorStoreError: Si la búsqueda falla.
        """
        ...

    def count(self) -> int:
        """Devuelve el número de fragmentos indexados."""
        ...
