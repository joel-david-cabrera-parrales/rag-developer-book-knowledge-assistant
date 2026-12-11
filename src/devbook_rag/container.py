"""Container de inyección de dependencias.

Instancia los adaptadores de infraestructura y los inyecta en los servicios de
negocio, según el proveedor configurado en :class:`devbook_rag.config.settings.Settings`.

Los adaptadores se instancian de forma perezosa (dentro de cada método) para
que el simple hecho de importar el contenedor (o ejecutar ``devbook --version``)
no cargue librerías pesadas como PyMuPDF.
"""

from __future__ import annotations

from devbook_rag.config.settings import Settings
from devbook_rag.domain.ports import (
    EmbeddingPort,
    LLMPort,
    PDFParserPort,
    VectorStorePort,
)
from devbook_rag.services.chat_service import ChatService
from devbook_rag.services.ingestion_service import IngestionService
from devbook_rag.services.retrieval_service import RetrievalService


class Container:
    """Contenedor de dependencias del proyecto.

    Construye los adaptadores de infraestructura y los servicios de negocio,
    inyectando los puertos adecuados según la configuración.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._vector_store: VectorStorePort | None = None

    @property
    def settings(self) -> Settings:
        return self._settings

    def pdf_parser(self) -> PDFParserPort:
        from devbook_rag.adapters.pdf.pymupdf_adapter import PyMuPDFAdapter

        return PyMuPDFAdapter()

    def vector_store(self) -> VectorStorePort:
        if self._vector_store is None:
            from devbook_rag.adapters.vector.qdrant_adapter import QdrantAdapter

            self._vector_store = QdrantAdapter(settings=self._settings)
        return self._vector_store

    def embedding(self) -> EmbeddingPort:
        if self._settings.llm_provider == "ollama":
            from devbook_rag.adapters.embeddings.ollama_embedding_adapter import (
                OllamaEmbeddingAdapter,
            )

            return OllamaEmbeddingAdapter(settings=self._settings)
        from devbook_rag.adapters.embeddings.openai_embedding_adapter import (
            OpenAIEmbeddingAdapter,
        )

        return OpenAIEmbeddingAdapter(settings=self._settings)

    def llm(self) -> LLMPort:
        if self._settings.llm_provider == "ollama":
            from devbook_rag.adapters.llm.ollama_llm_adapter import OllamaAdapter

            return OllamaAdapter(settings=self._settings)
        from devbook_rag.adapters.llm.openai_llm_adapter import OpenAIAdapter

        return OpenAIAdapter(settings=self._settings)

    def ingestion_service(self) -> IngestionService:
        return IngestionService(
            pdf_parser=self.pdf_parser(),
            embedding=self.embedding(),
            vector_store=self.vector_store(),
            settings=self._settings,
        )

    def retrieval_service(self) -> RetrievalService:
        return RetrievalService(
            vector_store=self.vector_store(),
            embedding=self.embedding(),
            settings=self._settings,
        )

    def chat_service(self) -> ChatService:
        return ChatService(
            retrieval_service=self.retrieval_service(),
            llm=self.llm(),
            settings=self._settings,
        )

    def close(self) -> None:
        """Libera recursos de los adaptadores (por ejemplo, cierra Qdrant)."""
        if self._vector_store is not None:
            close_fn = getattr(self._vector_store, "close", None)
            if callable(close_fn):
                close_fn()
            self._vector_store = None
