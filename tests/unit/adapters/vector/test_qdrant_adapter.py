"""Pruebas unitarias para el adapter Qdrant (VectorStorePort)."""

from unittest.mock import MagicMock, patch

import pytest

from devbook_rag.adapters.vector.qdrant_adapter import QdrantAdapter
from devbook_rag.domain.entities import (
    DocumentChunk,
    EmbeddedChunk,
    RetrievedChunk,
)
from devbook_rag.domain.ports import VectorStoreError


class TestQdrantAdapter:
    """Pruebas para QdrantAdapter."""

    def _make_adapter_with_mock_client(self, settings) -> tuple[QdrantAdapter, MagicMock]:
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False
        with patch(
            "devbook_rag.adapters.vector.qdrant_adapter.QdrantClient",
            return_value=mock_client,
        ):
            adapter = QdrantAdapter(settings=settings, path="./test_qdrant_data")
        return adapter, mock_client

    def test_ensure_collection_creates_with_dimensions(
        self, sample_embedded_chunks: list[EmbeddedChunk], settings
    ) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)

        adapter.ensure_collection(dimensions=len(sample_embedded_chunks[0].vector))

        mock_client.create_collection.assert_called_once()
        call_kwargs = mock_client.create_collection.call_args.kwargs
        assert call_kwargs["collection_name"] == "devbook_chunks"
        assert call_kwargs["vectors_config"].size == 3

    def test_upsert_and_count(self, sample_embedded_chunks: list[EmbeddedChunk], settings) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)
        adapter.ensure_collection(dimensions=3)
        mock_client.count.return_value.count = len(sample_embedded_chunks)

        adapter.upsert(sample_embedded_chunks)

        mock_client.upsert.assert_called_once()
        # Verify chunk_id is stored in payload
        call_kwargs = mock_client.upsert.call_args.kwargs
        points = call_kwargs["points"]
        assert points[0].payload["chunk_id"] == "c1"
        assert adapter.count() == len(sample_embedded_chunks)

    def test_search_returns_retrieved_chunks(
        self, sample_embedded_chunks: list[EmbeddedChunk], settings
    ) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)

        mock_point = MagicMock()
        mock_point.id = "some-uuid"
        mock_point.score = 0.95
        mock_point.payload = {
            "chunk_id": "c1",
            "text": "texto recuperado",
            "page_number": 1,
            "book_id": "libro",
        }
        mock_response = MagicMock()
        mock_response.points = [mock_point]
        mock_client.query_points.return_value = mock_response

        results = adapter.search((0.1, 0.2, 0.3), top_k=4)

        assert len(results) == 1
        assert isinstance(results[0], RetrievedChunk)
        assert results[0].score == 0.95
        assert results[0].chunk.page_number == 1
        assert results[0].chunk.id == "c1"

    def test_search_applies_book_id_filter(
        self, sample_embedded_chunks: list[EmbeddedChunk], settings
    ) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        adapter.search((0.1, 0.2, 0.3), top_k=4, book_id="libro-1")

        call_kwargs = mock_client.query_points.call_args.kwargs
        query_filter = call_kwargs["query_filter"]
        assert query_filter is not None
        # Verificar que el filtro restringe por book_id con el valor correcto
        must_conditions = query_filter.must
        assert len(must_conditions) == 1
        field_condition = must_conditions[0]
        assert field_condition.key == "book_id"
        assert field_condition.match.value == "libro-1"

    def test_search_without_book_id_has_no_filter(
        self, sample_embedded_chunks: list[EmbeddedChunk], settings
    ) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        adapter.search((0.1, 0.2, 0.3), top_k=4)

        call_kwargs = mock_client.query_points.call_args.kwargs
        assert call_kwargs["query_filter"] is None

    def test_search_respects_top_k(
        self, sample_embedded_chunks: list[EmbeddedChunk], settings
    ) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response

        results = adapter.search((0.1, 0.2, 0.3), top_k=1)

        assert len(results) == 0
        mock_client.query_points.assert_called_once()
        call_kwargs = mock_client.query_points.call_args.kwargs
        assert call_kwargs["limit"] == 1

    def test_search_raises_on_attribute_error(self, settings) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)
        mock_client.query_points.side_effect = AttributeError("no query_points")

        with pytest.raises(VectorStoreError):
            adapter.search((0.1, 0.2, 0.3))

    def test_upsert_raises_on_failure(self, settings) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)
        mock_client.upsert.side_effect = Exception("fallo de bd")

        with pytest.raises(VectorStoreError):
            adapter.upsert(
                [
                    EmbeddedChunk(
                        chunk=DocumentChunk(
                            id="c1",
                            text="texto",
                            page_number=1,
                        ),
                        vector=(0.1, 0.2, 0.3),
                    )
                ]
            )

    def test_close_releases_client(self, settings) -> None:
        adapter, mock_client = self._make_adapter_with_mock_client(settings)

        adapter.close()

        mock_client.close.assert_called_once()

    def test_context_manager(self, settings) -> None:
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False
        with (
            patch(
                "devbook_rag.adapters.vector.qdrant_adapter.QdrantClient",
                return_value=mock_client,
            ),
            QdrantAdapter(settings=settings, path="./test_qdrant_data") as adapter,
        ):
            assert adapter is not None

        mock_client.close.assert_called_once()
