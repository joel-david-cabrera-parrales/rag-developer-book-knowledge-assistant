"""Pruebas unitarias para el adapter Ollama Embeddings (EmbeddingPort)."""

from unittest.mock import MagicMock, patch

import pytest

from devbook_rag.adapters.embeddings.ollama_embedding_adapter import (
    OllamaEmbeddingAdapter,
)
from devbook_rag.config.settings import Settings
from devbook_rag.domain.ports import EmbeddingError


class TestOllamaEmbeddingAdapter:
    """Pruebas para OllamaEmbeddingAdapter."""

    @patch("devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client")
    def test_dimensions_property(self, mock_client_class: MagicMock) -> None:
        settings = Settings(ollama_embedding_model="nomic-embed-text")
        adapter = OllamaEmbeddingAdapter(settings=settings)

        assert adapter.dimensions == 768

    @patch("devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client")
    def test_embed_documents_returns_vectors(self, mock_client_class: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.embeddings.side_effect = [
            {"embedding": [0.1, 0.2, 0.3]},
            {"embedding": [0.4, 0.5, 0.6]},
        ]
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_embedding_model="nomic-embed-text")
        adapter = OllamaEmbeddingAdapter(settings=settings)

        vectors = adapter.embed_documents(["texto uno", "texto dos"])

        assert len(vectors) == 2
        assert vectors[0] == (0.1, 0.2, 0.3)
        assert vectors[1] == (0.4, 0.5, 0.6)
        assert mock_client.embeddings.call_count == 2

    @patch("devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client")
    def test_embed_query_returns_vector(self, mock_client_class: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.embeddings.return_value = {"embedding": [0.1, 0.2, 0.3]}
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_embedding_model="nomic-embed-text")
        adapter = OllamaEmbeddingAdapter(settings=settings)

        vector = adapter.embed_query("consulta del usuario")

        assert vector == (0.1, 0.2, 0.3)

    @patch("devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client")
    def test_embed_documents_raises_on_error(self, mock_client_class: MagicMock) -> None:
        import ollama

        mock_client = MagicMock()
        mock_client.embeddings.side_effect = ollama.ResponseError(
            "connection error", status_code=500
        )
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_embedding_model="nomic-embed-text")
        adapter = OllamaEmbeddingAdapter(settings=settings)

        with pytest.raises(EmbeddingError):
            adapter.embed_documents(["texto"])

    @patch("devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client")
    def test_embed_query_raises_on_error(self, mock_client_class: MagicMock) -> None:
        import ollama

        mock_client = MagicMock()
        mock_client.embeddings.side_effect = ollama.ResponseError(
            "connection error", status_code=500
        )
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_embedding_model="nomic-embed-text")
        adapter = OllamaEmbeddingAdapter(settings=settings)

        with pytest.raises(EmbeddingError):
            adapter.embed_query("consulta")
