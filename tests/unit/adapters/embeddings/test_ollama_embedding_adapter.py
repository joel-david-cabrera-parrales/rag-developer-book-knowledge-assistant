"""Pruebas unitarias para el adapter Ollama Embeddings (EmbeddingPort)."""

from unittest.mock import patch

import pytest

from devbook_rag.adapters.embeddings.ollama_embedding_adapter import (
    OllamaEmbeddingAdapter,
)
from devbook_rag.config.settings import Settings
from devbook_rag.domain.ports import EmbeddingError


class FakeOllamaClient:
    """Cliente falso de Ollama para pruebas sin depender de MagicMock."""

    def __init__(self, host: str, raise_error: bool = False) -> None:
        self.host = host
        self.last_call: tuple[str, list[str]] | None = None
        self.raise_error = raise_error

    def embed(self, model: str, input: list[str]) -> dict:
        self.last_call = (model, input)
        if self.raise_error:
            import ollama

            raise ollama.ResponseError("connection error", status_code=500)
        return {
            "embeddings": [[0.1, 0.2, 0.3] for _ in input],
        }


class TestOllamaEmbeddingAdapter:
    """Pruebas para OllamaEmbeddingAdapter."""

    def test_dimensions_property(self) -> None:
        settings = Settings(ollama_embedding_model="nomic-embed-text")
        adapter = OllamaEmbeddingAdapter(settings=settings)

        assert adapter.dimensions == 768

    def test_dimensions_unknown_model_raises(self) -> None:
        settings = Settings(ollama_embedding_model="modelo-desconocido")
        adapter = OllamaEmbeddingAdapter(settings=settings)

        with pytest.raises(EmbeddingError):
            _ = adapter.dimensions

    def test_embed_documents_returns_vectors(self) -> None:
        fake_client = FakeOllamaClient(host="http://localhost:11434")

        with patch(
            "devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client",
            return_value=fake_client,
        ):
            settings = Settings(ollama_embedding_model="nomic-embed-text")
            adapter = OllamaEmbeddingAdapter(settings=settings)

            vectors = adapter.embed_documents(["texto uno", "texto dos"])

            assert len(vectors) == 2
            assert vectors[0] == (0.1, 0.2, 0.3)
            assert vectors[1] == (0.1, 0.2, 0.3)
            assert fake_client.last_call == (
                "nomic-embed-text",
                ["texto uno", "texto dos"],
            )

    def test_embed_query_returns_vector(self) -> None:
        fake_client = FakeOllamaClient(host="http://localhost:11434")

        with patch(
            "devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client",
            return_value=fake_client,
        ):
            settings = Settings(ollama_embedding_model="nomic-embed-text")
            adapter = OllamaEmbeddingAdapter(settings=settings)

            vector = adapter.embed_query("consulta del usuario")

            assert vector == (0.1, 0.2, 0.3)
            assert fake_client.last_call == (
                "nomic-embed-text",
                ["consulta del usuario"],
            )

    def test_embed_documents_raises_on_error(self) -> None:
        fake_client = FakeOllamaClient(host="http://localhost:11434", raise_error=True)

        with patch(
            "devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client",
            return_value=fake_client,
        ):
            settings = Settings(ollama_embedding_model="nomic-embed-text")
            adapter = OllamaEmbeddingAdapter(settings=settings)

            with pytest.raises(EmbeddingError):
                adapter.embed_documents(["texto"])

    def test_embed_query_raises_on_error(self) -> None:
        fake_client = FakeOllamaClient(host="http://localhost:11434", raise_error=True)

        with patch(
            "devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client",
            return_value=fake_client,
        ):
            settings = Settings(ollama_embedding_model="nomic-embed-text")
            adapter = OllamaEmbeddingAdapter(settings=settings)

            with pytest.raises(EmbeddingError):
                adapter.embed_query("consulta")
