"""Pruebas unitarias para el container de inyección de dependencias."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from devbook_rag.adapters.embeddings.ollama_embedding_adapter import (
    OllamaEmbeddingAdapter,
)
from devbook_rag.adapters.embeddings.openai_embedding_adapter import (
    OpenAIEmbeddingAdapter,
)
from devbook_rag.adapters.llm.ollama_llm_adapter import OllamaAdapter
from devbook_rag.adapters.llm.openai_llm_adapter import OpenAIAdapter
from devbook_rag.config.settings import Settings
from devbook_rag.container import Container


class TestContainer:
    """Pruebas para Container."""

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_container_uses_openai_by_default(
        self, mock_openai_llm: MagicMock, mock_openai_emb: MagicMock
    ) -> None:
        container = Container(settings=Settings(llm_provider="openai"))

        embedding = container.embedding()
        llm = container.llm()

        assert isinstance(embedding, OpenAIEmbeddingAdapter)
        assert isinstance(llm, OpenAIAdapter)

    @patch("devbook_rag.adapters.embeddings.ollama_embedding_adapter.ollama.Client")
    @patch("devbook_rag.adapters.llm.ollama_llm_adapter.ollama.Client")
    def test_container_uses_ollama(
        self, mock_ollama_llm: MagicMock, mock_ollama_emb: MagicMock
    ) -> None:
        container = Container(settings=Settings(llm_provider="ollama"))

        embedding = container.embedding()
        llm = container.llm()

        assert isinstance(embedding, OllamaEmbeddingAdapter)
        assert isinstance(llm, OllamaAdapter)

    @patch("devbook_rag.adapters.pdf.pymupdf_adapter.fitz.open")
    def test_container_pdf_parser(self, mock_fitz_open: MagicMock) -> None:
        from devbook_rag.adapters.pdf.pymupdf_adapter import PyMuPDFAdapter

        container = Container(settings=Settings())
        parser = container.pdf_parser()

        assert isinstance(parser, PyMuPDFAdapter)

    def test_container_vector_store(self, tmp_path: Path) -> None:
        container = Container(settings=Settings(qdrant_path=str(tmp_path / "qdrant")))
        store = container.vector_store()

        from devbook_rag.adapters.vector.qdrant_adapter import QdrantAdapter

        assert isinstance(store, QdrantAdapter)
        assert container.settings.qdrant_path == str(tmp_path / "qdrant")

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_ingestion_service_wiring(
        self, mock_openai_llm: MagicMock, mock_openai_emb: MagicMock
    ) -> None:
        container = Container(settings=Settings())
        service = container.ingestion_service()

        from devbook_rag.services.ingestion_service import IngestionService

        assert isinstance(service, IngestionService)

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_retrieval_service_wiring(
        self, mock_openai_llm: MagicMock, mock_openai_emb: MagicMock
    ) -> None:
        container = Container(settings=Settings())
        service = container.retrieval_service()

        from devbook_rag.services.retrieval_service import RetrievalService

        assert isinstance(service, RetrievalService)

    @patch("devbook_rag.adapters.embeddings.openai_embedding_adapter.OpenAI")
    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_chat_service_wiring(
        self, mock_openai_llm: MagicMock, mock_openai_emb: MagicMock
    ) -> None:
        container = Container(settings=Settings())
        service = container.chat_service()

        from devbook_rag.services.chat_service import ChatService

        assert isinstance(service, ChatService)
