"""Pruebas unitarias para RetrievalService."""

from collections.abc import Sequence

from devbook_rag.domain.entities import (
    DocumentChunk,
    EmbeddedChunk,
    RetrievedChunk,
)
from devbook_rag.services.retrieval_service import RetrievalService


class FakeEmbedding:
    """Fake que implementa EmbeddingPort para tests de recuperación."""

    def __init__(self, dimensions: int = 3) -> None:
        self.dimensions = dimensions
        self.queries: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
        return [(0.1, 0.2, 0.3) for _ in texts]

    def embed_query(self, text: str) -> tuple[float, ...]:
        self.queries.append(text)
        return (0.1, 0.2, 0.3)


class FakeVectorStore:
    """Fake que implementa VectorStorePort para tests de recuperación."""

    def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
        self._results = results or []
        self.search_calls: list[tuple[Sequence[float], dict]] = []

    def ensure_collection(
        self,
        *,
        dimensions: int,
        distance: str = "cosine",
    ) -> None:
        pass

    def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        pass

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        book_id: str | None = None,
    ) -> Sequence[RetrievedChunk]:
        self.search_calls.append((query_vector, {"top_k": top_k, "book_id": book_id}))
        return self._results

    def count(self) -> int:
        return 0


class TestRetrievalService:
    """Pruebas para RetrievalService."""

    def test_search_returns_retrieved_chunks(
        self,
        settings,
    ) -> None:
        chunk = DocumentChunk(id="c1", text="texto recuperado", page_number=5)
        results = [RetrievedChunk(chunk=chunk, score=0.95)]

        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore(results=results)

        service = RetrievalService(
            vector_store=store,
            embedding=embedding,
            settings=settings,
        )

        retrieved = service.search("consulta del usuario", top_k=4)

        assert len(retrieved) == 1
        assert retrieved[0].score == 0.95
        assert retrieved[0].chunk.page_number == 5
        assert embedding.queries == ["consulta del usuario"]

    def test_search_passes_top_k_to_store(
        self,
        settings,
    ) -> None:
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore(results=[])

        service = RetrievalService(
            vector_store=store,
            embedding=embedding,
            settings=settings,
        )

        service.search("consulta", top_k=2)

        assert store.search_calls[0][1]["top_k"] == 2

    def test_search_passes_book_id_to_store(
        self,
        settings,
    ) -> None:
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore(results=[])

        service = RetrievalService(
            vector_store=store,
            embedding=embedding,
            settings=settings,
        )

        service.search("consulta", top_k=4, book_id="libro-1")

        assert store.search_calls[0][1]["book_id"] == "libro-1"

    def test_search_returns_empty_when_no_results(
        self,
        settings,
    ) -> None:
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore(results=[])

        service = RetrievalService(
            vector_store=store,
            embedding=embedding,
            settings=settings,
        )

        retrieved = service.search("consulta inexistente", top_k=4)

        assert retrieved == []

    def test_search_uses_settings_top_k_by_default(
        self,
        settings,
    ) -> None:
        settings.retrieval_top_k = 7
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore(results=[])

        service = RetrievalService(
            vector_store=store,
            embedding=embedding,
            settings=settings,
        )

        service.search("consulta")

        assert store.search_calls[0][1]["top_k"] == 7

    def test_best_score_uses_max_not_first(
        self,
        settings,
    ) -> None:
        from devbook_rag.services.retrieval_service import RetrievalService

        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore(results=[])

        service = RetrievalService(
            vector_store=store,
            embedding=embedding,
            settings=settings,
        )

        chunks = [
            RetrievedChunk(
                chunk=DocumentChunk(id="c1", text="bajo", page_number=1),
                score=0.1,
            ),
            RetrievedChunk(
                chunk=DocumentChunk(id="c2", text="alto", page_number=2),
                score=0.9,
            ),
            RetrievedChunk(
                chunk=DocumentChunk(id="c3", text="medio", page_number=3),
                score=0.5,
            ),
        ]

        assert service.best_score(chunks) == 0.9
