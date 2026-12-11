"""Contrato (puerto) para la generación de embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


class EmbeddingError(Exception):
    """Error al generar embeddings."""


@runtime_checkable
class EmbeddingPort(Protocol):
    """Puerto que convierte texto en vectores densos.

    Aísla al dominio de proveedores concretos (OpenAI, BGE-M3 local, etc.).
    """

    @property
    def dimensions(self) -> int:
        """Dimensión de los vectores generados por el adapter."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
        """Genera embeddings para un lote de fragmentos.

        Args:
            texts: Textos a vectorizar, en el mismo orden en que se devuelven.

        Returns:
            Un vector por cada texto de entrada.

        Raises:
            EmbeddingError: Si el proveedor falla o devuelve un resultado
                inconsistente.
        """
        ...

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Genera el embedding de una consulta del usuario.

        Args:
            text: Consulta a vectorizar.

        Returns:
            Vector denso de dimensión ``dimensions``.

        Raises:
            EmbeddingError: Si el proveedor falla.
        """
        ...
