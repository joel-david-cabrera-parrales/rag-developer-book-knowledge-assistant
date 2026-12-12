"""Adapter de vector store basado en Qdrant (modo embebido en disco).

Implementa :class:`devbook_rag.domain.ports.vector_store.VectorStorePort`.
"""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from devbook_rag.config.settings import Settings
from devbook_rag.domain.entities import (
    DocumentChunk,
    EmbeddedChunk,
    RetrievedChunk,
)
from devbook_rag.domain.ports import VectorStoreError


def _chunk_id_to_uuid(chunk_id: str) -> str:
    """Convierte un ID de chunk arbitrario en un UUID determinista."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantAdapter:
    """Almacena y busca fragmentos vectoriales en Qdrant embebido.

    Soporta uso como contexto para cerrar la conexión al salir del bloque.
    """

    def __init__(
        self,
        settings: Settings,
        path: str | None = None,
        collection: str | None = None,
    ) -> None:
        self._settings = settings
        self._path = path or settings.qdrant_path
        self._collection = collection or settings.qdrant_collection
        self._client = QdrantClient(path=self._path)

    def __enter__(self) -> QdrantAdapter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Cierra la conexión con Qdrant (libera locks del modo embebido)."""
        with contextlib.suppress(Exception):
            self._client.close()

    def ensure_collection(
        self,
        *,
        dimensions: int,
        distance: str = "cosine",
    ) -> None:
        """Crea la colección si no existe, verificando la dimensión."""
        try:
            exists = self._client.collection_exists(collection_name=self._collection)
        except AttributeError:
            raise
        except Exception as exc:
            raise VectorStoreError("No se pudo consultar colecciones de Qdrant") from exc

        if not exists:
            try:
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config=qdrant_models.VectorParams(
                        size=dimensions,
                        distance=qdrant_models.Distance[distance.upper()],
                    ),
                )
            except AttributeError:
                raise
            except Exception as exc:
                raise VectorStoreError(
                    f"No se pudo crear la colección '{self._collection}'"
                ) from exc

    def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        """Inserta o actualiza fragmentos con sus vectores."""
        if not chunks:
            return

        try:
            points = [
                qdrant_models.PointStruct(
                    id=_chunk_id_to_uuid(chunk.chunk.id),
                    vector=list(chunk.vector),
                    payload={
                        "chunk_id": chunk.chunk.id,
                        "text": chunk.chunk.text,
                        "page_number": chunk.chunk.page_number,
                        "book_id": chunk.chunk.book_id,
                    },
                )
                for chunk in chunks
            ]
            self._client.upsert(
                collection_name=self._collection,
                points=points,
            )
        except AttributeError:
            raise
        except Exception as exc:
            raise VectorStoreError("No se pudieron insertar los fragmentos") from exc

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        book_id: str | None = None,
    ) -> Sequence[RetrievedChunk]:
        """Devuelve los fragmentos más cercanos al vector de consulta."""
        query_filter = None
        if book_id is not None:
            query_filter = qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="book_id",
                        match=qdrant_models.MatchValue(value=book_id),
                    )
                ]
            )

        try:
            search_result = self._client.query_points(
                collection_name=self._collection,
                query=list(query_vector),
                limit=top_k,
                query_filter=query_filter,
            )
        except AttributeError as exc:
            raise VectorStoreError(
                "El cliente de Qdrant no soporta query_points (versión antigua)"
            ) from exc
        except Exception as exc:
            raise VectorStoreError("No se pudo realizar la búsqueda") from exc

        results: list[RetrievedChunk] = []
        for point in search_result.points:
            payload = point.payload or {}
            chunk = DocumentChunk(
                id=str(payload.get("chunk_id", point.id)),
                text=payload.get("text", ""),
                page_number=int(payload.get("page_number", 0)),
                book_id=payload.get("book_id"),
            )
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(point.score),
                )
            )
        return results

    def count(self) -> int:
        """Devuelve el número de fragmentos indexados."""
        try:
            info = self._client.count(
                collection_name=self._collection,
                exact=True,
            )
            return int(info.count)
        except AttributeError:
            raise
        except Exception as exc:
            raise VectorStoreError("No se pudo contar los fragmentos") from exc
