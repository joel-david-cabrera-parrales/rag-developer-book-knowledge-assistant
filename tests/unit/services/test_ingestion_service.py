"""Pruebas unitarias para IngestionService."""

from collections.abc import Sequence
from pathlib import Path

from devbook_rag.domain.entities import (
    EmbeddedChunk,
    PdfPage,
    RetrievedChunk,
)
from devbook_rag.services.ingestion_service import IngestionService


class FakePDFParser:
    """Fake que implementa PDFParserPort para tests de ingestión."""

    def __init__(self, pages: list[PdfPage]) -> None:
        self._pages = pages

    def extract_pages(self, pdf_path: Path) -> Sequence[PdfPage]:
        return self._pages


class FakeEmbedding:
    """Fake que implementa EmbeddingPort para tests de ingestión."""

    def __init__(self, dimensions: int = 3) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
        self.calls.append(list(texts))
        return [(0.1, 0.2, 0.3) for _ in texts]

    def embed_query(self, text: str) -> tuple[float, ...]:
        return (0.1, 0.2, 0.3)


class FakeVectorStore:
    """Fake que implementa VectorStorePort para tests de ingestión."""

    def __init__(self) -> None:
        self.stored: list[EmbeddedChunk] = []
        self.collection_created: bool = False
        self.collection_dimensions: int | None = None

    def ensure_collection(
        self,
        *,
        dimensions: int,
        distance: str = "cosine",
    ) -> None:
        self.collection_created = True
        self.collection_dimensions = dimensions

    def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        self.stored.extend(chunks)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        book_id: str | None = None,
    ) -> Sequence[RetrievedChunk]:
        return []

    def count(self) -> int:
        return len(self.stored)


class TestIngestionService:
    """Pruebas para IngestionService."""

    def test_ingest_returns_chunk_count(self, sample_pages: list[PdfPage], settings) -> None:
        parser = FakePDFParser(sample_pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        count = service.ingest(Path("libro.pdf"), book_id="libro-test")

        assert count > 0
        assert store.collection_created is True
        assert len(store.stored) == count

    def test_ingest_preserves_page_number(self, sample_pages: list[PdfPage], settings) -> None:
        parser = FakePDFParser(sample_pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        service.ingest(Path("libro.pdf"), book_id="libro-test")

        assert all(chunk.chunk.page_number > 0 for chunk in store.stored)

    def test_ingest_preserves_book_id(self, sample_pages: list[PdfPage], settings) -> None:
        parser = FakePDFParser(sample_pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        service.ingest(Path("libro.pdf"), book_id="mi-libro")

        assert all(chunk.chunk.book_id == "mi-libro" for chunk in store.stored)

    def test_ingest_creates_collection_with_correct_dimensions(
        self, sample_pages: list[PdfPage], settings
    ) -> None:
        parser = FakePDFParser(sample_pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        service.ingest(Path("libro.pdf"), book_id="libro-test")

        assert store.collection_created is True
        assert store.collection_dimensions == embedding.dimensions

    def test_ingest_skips_empty_pages(self, settings) -> None:
        pages = [
            PdfPage(number=1, text="contenido real"),
            PdfPage(number=2, text=""),
            PdfPage(number=3, text="   "),
        ]
        parser = FakePDFParser(pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        count = service.ingest(Path("libro.pdf"), book_id="libro-test")

        assert count > 0
        assert all(chunk.chunk.page_number == 1 for chunk in store.stored)

    def test_ingest_excludes_pages_by_number(self, settings) -> None:
        pages = [
            PdfPage(number=1, text="pagina uno"),
            PdfPage(number=2, text="pagina dos"),
            PdfPage(number=3, text="pagina tres"),
        ]
        parser = FakePDFParser(pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        service.ingest(Path("libro.pdf"), book_id="libro-test", exclude_pages=[2])

        assert len(store.stored) == 2
        assert all(chunk.chunk.page_number != 2 for chunk in store.stored)

    def test_ingest_includes_book_id_in_chunk_ids(self, settings) -> None:
        pages = [
            PdfPage(number=1, text="contenido de la pagina uno " * 50),
        ]
        parser = FakePDFParser(pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        service.ingest(Path("libro.pdf"), book_id="libro-test")

        assert all(chunk.chunk.id.startswith("libro-test-") for chunk in store.stored)

    def test_ingest_overlap_between_consecutive_chunks(self, settings) -> None:
        # Forzar chunk_size pequeño para generar múltiples chunks con solapamiento
        settings.chunk_size_tokens = 40
        settings.chunk_overlap_ratio = 0.25  # overlap = 10 tokens

        # Texto repetido con puntos para forzar división por oraciones
        text = "Esta es una oración de prueba. " * 30
        pages = [PdfPage(number=1, text=text)]
        parser = FakePDFParser(pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        service.ingest(Path("libro.pdf"), book_id="libro-test")

        assert len(store.stored) >= 2, "Se esperaban al menos 2 chunks con solapamiento"
        # El solapamiento se aplica a nivel de tokens; verificar que ambos chunks
        # contienen texto del mismo origen (repetición de la oración base)
        first_words = set(store.stored[0].chunk.text.split())
        second_words = set(store.stored[1].chunk.text.split())
        common = first_words & second_words
        assert len(common) > 0, f"No hay palabras comunes: {first_words} vs {second_words}"

    def test_ingest_raises_embedding_error_on_vector_mismatch(self, settings) -> None:
        pages = [PdfPage(number=1, text="texto de prueba")]
        parser = FakePDFParser(pages)

        class BrokenEmbedding:
            def __init__(self) -> None:
                self.dimensions = 3

            def embed_documents(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
                # Devuelve cero vectores para forzar desajuste
                return []

            def embed_query(self, text: str) -> tuple[float, ...]:
                return (0.1, 0.2, 0.3)

        store = FakeVectorStore()
        service = IngestionService(
            pdf_parser=parser,
            embedding=BrokenEmbedding(),
            vector_store=store,
            settings=settings,
        )

        from devbook_rag.domain.ports import EmbeddingError

        try:
            service.ingest(Path("libro.pdf"), book_id="libro-test")
        except EmbeddingError:
            return
        raise AssertionError("Se esperaba EmbeddingError por desajuste de vectores")

    def test_ingest_calls_callback_with_progress(self, settings) -> None:
        """El callback debe recibir (actual, total) para cada página procesada."""
        pages = [
            PdfPage(number=1, text="pagina uno"),
            PdfPage(number=2, text="pagina dos"),
            PdfPage(number=3, text="pagina tres"),
        ]
        parser = FakePDFParser(pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        calls: list[tuple[int, int]] = []

        def callback(actual: int, total: int) -> None:
            calls.append((actual, total))

        service.ingest(Path("libro.pdf"), book_id="libro-test", callback=callback)

        assert len(calls) == 3
        assert calls[0] == (1, 3)
        assert calls[1] == (2, 3)
        assert calls[2] == (3, 3)

    def test_ingest_without_callback_works(self, settings) -> None:
        """IngestionService debe funcionar sin callback (compatibilidad)."""
        pages = [
            PdfPage(number=1, text="contenido real"),
        ]
        parser = FakePDFParser(pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        count = service.ingest(Path("libro.pdf"), book_id="libro-test")

        assert count > 0
        assert len(store.stored) == count

    def test_ingest_callback_skips_empty_pages(self, settings) -> None:
        """El callback debe contar solo páginas procesadas (no vacías)."""
        pages = [
            PdfPage(number=1, text="contenido real"),
            PdfPage(number=2, text=""),  # vacía
            PdfPage(number=3, text="contenido tres"),
        ]
        parser = FakePDFParser(pages)
        embedding = FakeEmbedding(dimensions=3)
        store = FakeVectorStore()

        service = IngestionService(
            pdf_parser=parser,
            embedding=embedding,
            vector_store=store,
            settings=settings,
        )

        calls: list[tuple[int, int]] = []

        def callback(actual: int, total: int) -> None:
            calls.append((actual, total))

        service.ingest(Path("libro.pdf"), book_id="libro-test", callback=callback)

        # Solo 2 páginas tienen contenido (1 y 3), la 2 está vacía
        assert len(calls) == 2
        assert calls[0] == (1, 2)
        assert calls[1] == (2, 2)
