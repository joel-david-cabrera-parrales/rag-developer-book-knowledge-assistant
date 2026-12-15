"""Pruebas unitarias para el adapter OpenAI Embeddings (EmbeddingPort)."""

from unittest.mock import MagicMock, patch

import pytest

from devbook_rag.adapters.embeddings.openai_embedding_adapter import (
    OpenAIEmbeddingAdapter,
)
from devbook_rag.domain.ports import EmbeddingError


class TestOpenAIEmbeddingAdapter:
    """Pruebas para OpenAIEmbeddingAdapter."""

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    def test_dimensions_property(self, mock_openai: MagicMock, settings) -> None:
        adapter = OpenAIEmbeddingAdapter(settings=settings, model="text-embedding-3-small")

        assert adapter.dimensions == 1536

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    def test_embed_documents_returns_vectors(self, mock_openai: MagicMock, settings) -> None:
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value.data = [
            MagicMock(embedding=[0.1, 0.2, 0.3]),
            MagicMock(embedding=[0.4, 0.5, 0.6]),
        ]
        mock_openai.return_value = mock_client

        adapter = OpenAIEmbeddingAdapter(settings=settings, model="text-embedding-3-small")

        vectors = adapter.embed_documents(["texto uno", "texto dos"])

        assert len(vectors) == 2
        assert vectors[0] == (0.1, 0.2, 0.3)
        assert vectors[1] == (0.4, 0.5, 0.6)

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    def test_embed_query_returns_vector(self, mock_openai: MagicMock, settings) -> None:
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value.data = [
            MagicMock(embedding=[0.1, 0.2, 0.3]),
        ]
        mock_openai.return_value = mock_client

        adapter = OpenAIEmbeddingAdapter(settings=settings, model="text-embedding-3-small")

        vector = adapter.embed_query("consulta del usuario")

        assert vector == (0.1, 0.2, 0.3)

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    def test_embed_documents_raises_on_api_error(self, mock_openai: MagicMock, settings) -> None:
        from openai import APIError

        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = APIError(
            "api error", request=MagicMock(), body=None
        )
        mock_openai.return_value = mock_client

        adapter = OpenAIEmbeddingAdapter(settings=settings, model="text-embedding-3-small")

        with pytest.raises(EmbeddingError):
            adapter.embed_documents(["texto"])

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    def test_embed_query_raises_on_api_error(self, mock_openai: MagicMock, settings) -> None:
        from openai import APIError

        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = APIError(
            "api error", request=MagicMock(), body=None
        )
        mock_openai.return_value = mock_client

        adapter = OpenAIEmbeddingAdapter(settings=settings, model="text-embedding-3-small")

        with pytest.raises(EmbeddingError):
            adapter.embed_query("consulta")

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    def test_dimensions_unknown_model_raises(self, mock_openai: MagicMock, settings) -> None:
        """Un modelo fuera de la tabla conocida lanza EmbeddingError, no un fallback."""
        adapter = OpenAIEmbeddingAdapter(settings=settings, model="modelo-desconocido")

        with pytest.raises(EmbeddingError, match="modelo-desconocido"):
            _ = adapter.dimensions

    def test_known_dimensions_table_is_module_level(self) -> None:
        """La tabla de dimensiones conocidas es una constante de módulo reutilizable."""
        from devbook_rag.adapters.embeddings.openai_embedding_adapter import (
            KNOWN_EMBEDDING_DIMENSIONS,
        )

        assert KNOWN_EMBEDDING_DIMENSIONS["text-embedding-3-small"] == 1536
        assert KNOWN_EMBEDDING_DIMENSIONS["text-embedding-3-large"] == 3072
        assert KNOWN_EMBEDDING_DIMENSIONS["text-embedding-ada-002"] == 1536
