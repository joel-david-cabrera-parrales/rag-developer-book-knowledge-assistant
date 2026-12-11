"""Pruebas unitarias para el puerto VectorStorePort."""

import pytest

from devbook_rag.domain.entities import DocumentChunk, EmbeddedChunk, RetrievedChunk
from devbook_rag.domain.ports import VectorStoreError, VectorStorePort


class FakeVectorStore:
    """Fake que implementa VectorStorePort para validar el contrato."""

    def __init__(self, dimensions: int = 3, fail: bool = False) -> None:
        self.dimensions = dimensions
        self.fail = fail
        self.stored: list[EmbeddedChunk] = []
        self.collection_created: tuple[int, str] | None = None

    def ensure_collection(self, *, dimensions: int, distance: str = "cosine") -> None:
        if self.fail:
            raise VectorStoreError("no se pudo crear la coleccion")
        self.collection_created = (dimensions, distance)

    def upsert(self, chunks: list[EmbeddedChunk]) -> None:
        if self.fail:
            raise VectorStoreError("no se pudo insertar")
        self.stored.extend(chunks)

    def search(
        self,
        query_vector: tuple[float, ...],
        *,
        top_k: int = 4,
        book_id: str | None = None,
    ) -> list[RetrievedChunk]:
        if self.fail:
            raise VectorStoreError("no se pudo buscar")
        chunk = DocumentChunk(id="c", text="texto", page_number=1)
        return [RetrievedChunk(chunk=chunk, score=0.9) for _ in range(min(top_k, 2))]

    def count(self) -> int:
        return len(self.stored)


def test_vector_store_port_exposes_methods() -> None:
    assert VectorStorePort.ensure_collection is not None
    assert VectorStorePort.upsert is not None
    assert VectorStorePort.search is not None
    assert VectorStorePort.count is not None


def test_fake_vector_store_ensure_collection() -> None:
    store = FakeVectorStore(dimensions=3)
    store.ensure_collection(dimensions=3, distance="cosine")

    assert store.collection_created == (3, "cosine")


def test_fake_vector_store_upsert_and_count() -> None:
    store = FakeVectorStore(dimensions=3)
    chunk = DocumentChunk(id="c", text="t", page_number=1)
    embedded = EmbeddedChunk(chunk=chunk, vector=(0.1, 0.2, 0.3))

    store.upsert([embedded])

    assert store.count() == 1


def test_fake_vector_store_search() -> None:
    store = FakeVectorStore(dimensions=3)
    results = store.search((0.1, 0.2, 0.3), top_k=4)

    assert len(results) == 2
    assert results[0].score == 0.9


def test_fake_vector_store_raises_on_failure() -> None:
    store = FakeVectorStore(dimensions=3, fail=True)

    with pytest.raises(VectorStoreError):
        store.ensure_collection(dimensions=3)

    with pytest.raises(VectorStoreError):
        store.upsert([])

    with pytest.raises(VectorStoreError):
        store.search((0.1, 0.2, 0.3))
