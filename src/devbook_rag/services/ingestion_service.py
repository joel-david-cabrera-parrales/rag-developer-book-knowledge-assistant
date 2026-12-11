"""Servicio de ingesta de documentos.

Orquesta el flujo: extraer páginas del PDF → chunking → embeddings → indexar
en el vector store. Depende únicamente de los puertos del dominio, no de
adapters concretos.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import tiktoken

from devbook_rag.config.settings import Settings
from devbook_rag.domain.entities import DocumentChunk, EmbeddedChunk
from devbook_rag.domain.ports import (
    EmbeddingError,
    EmbeddingPort,
    PDFParserPort,
    VectorStorePort,
)

DEFAULT_BATCH_SIZE = 64


class IngestionService:
    """Ingesta un libro técnico y lo indexa en el vector store.

    Responsabilidades (RF01, RF02, RF03, RF04):
    - Extraer texto preservando el número de página real.
    - Descartar páginas vacías o por rango excluido (RF02).
    - Fragmentar en bloques de 500-700 tokens con 10 % de solapamiento,
      respetando límites de párrafo (RF03).
    - Generar embeddings y persistir en Qdrant una sola vez (RF04).
    """

    def __init__(
        self,
        pdf_parser: PDFParserPort,
        embedding: EmbeddingPort,
        vector_store: VectorStorePort,
        settings: Settings,
    ) -> None:
        self._pdf_parser = pdf_parser
        self._embedding = embedding
        self._vector_store = vector_store
        self._settings = settings
        self._chunk_tokens = settings.chunk_size_tokens
        self._overlap_tokens = max(
            1, int(settings.chunk_size_tokens * settings.chunk_overlap_ratio)
        )
        self._tokenizer = tiktoken.get_encoding("cl100k_base")

    def ingest(
        self,
        pdf_path: Path,
        *,
        book_id: str | None = None,
        exclude_pages: Sequence[int] | None = None,
        callback: Callable[[int, int], None] | None = None,
    ) -> int:
        """Procesa un PDF y lo indexa.

        Args:
            pdf_path: Ruta al archivo PDF.
            book_id: Identificador opcional del libro (Fase 2 multi-libro).
                Si no se pasa, se usa ``settings.book_id``.
            exclude_pages: Números de página a descartar (RF02).
            callback: Función llamada con (actual, total) por cada página
                procesada. Útil para mostrar progreso por consola.

        Returns:
            Número de fragmentos indexados.

        Raises:
            PDFParsingError: Si el PDF no se puede leer.
            EmbeddingError: Si falla la generación de embeddings.
            VectorStoreError: Si falla la indexación.
        """
        pages = self._pdf_parser.extract_pages(pdf_path)
        if book_id is None:
            book_id = self._settings.book_id

        exclude_set = set(exclude_pages or [])
        if self._settings.book_exclude_pages:
            for token in self._settings.book_exclude_pages.split(","):
                token = token.strip()
                if not token:
                    continue
                if "-" in token:
                    start, end = token.split("-", 1)
                    exclude_set.update(range(int(start), int(end) + 1))
                else:
                    exclude_set.add(int(token))

        # Filtrar páginas válidas para saber el total antes de procesar
        valid_pages = [
            page
            for page in pages
            if page.number not in exclude_set and page.text and page.text.strip()
        ]
        total_pages = len(valid_pages)

        self._vector_store.ensure_collection(
            dimensions=self._embedding.dimensions,
            distance="cosine",
        )

        chunks: list[DocumentChunk] = []
        for current, page in enumerate(valid_pages, start=1):
            page_chunks = self._chunk_page(page.text, page.number, book_id)
            chunks.extend(page_chunks)
            if callback is not None:
                callback(current, total_pages)

        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        vectors = self._embed_in_batches(texts)

        if len(vectors) != len(chunks):
            raise EmbeddingError(
                f"Se esperaban {len(chunks)} vectores pero se obtuvieron {len(vectors)}"
            )

        embedded_chunks = [
            EmbeddedChunk(chunk=c, vector=v) for c, v in zip(chunks, vectors, strict=False)
        ]

        self._vector_store.upsert(embedded_chunks)

        return len(embedded_chunks)

    def _embed_in_batches(
        self, texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE
    ) -> list[tuple[float, ...]]:
        """Genera embeddings en lotes para evitar límites de la API."""
        all_vectors: list[tuple[float, ...]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batch_vectors = self._embedding.embed_documents(list(batch))
            all_vectors.extend(batch_vectors)
        return all_vectors

    def _chunk_page(
        self,
        text: str,
        page_number: int,
        book_id: str | None = None,
        chunk_index: int = 0,
    ) -> list[DocumentChunk]:
        """Fragmenta el texto de una página en bloques con solapamiento."""
        paragraphs = self._split_paragraphs(text)

        chunks: list[DocumentChunk] = []
        current_text = ""
        current_tokens = 0

        for paragraph in paragraphs:
            para_tokens = len(self._tokenizer.encode(paragraph))

            if para_tokens > self._chunk_tokens:
                if current_text:
                    chunks.append(self._make_chunk(current_text, page_number, book_id, chunk_index))
                    chunk_index += 1
                    current_text = ""
                    current_tokens = 0

                sentence_chunks = self._split_large_paragraph(
                    paragraph, page_number, book_id, chunk_index
                )
                chunks.extend(sentence_chunks)
                chunk_index += len(sentence_chunks)
                continue

            if current_tokens + para_tokens > self._chunk_tokens and current_text:
                chunks.append(self._make_chunk(current_text, page_number, book_id, chunk_index))
                chunk_index += 1
                current_text = self._overlap_text(current_text)
                current_tokens = len(self._tokenizer.encode(current_text))

            if current_text:
                current_text += "\n\n" + paragraph
            else:
                current_text = paragraph
            current_tokens += para_tokens

        if current_text.strip():
            chunks.append(self._make_chunk(current_text, page_number, book_id, chunk_index))

        return chunks

    def _split_paragraphs(self, text: str) -> list[str]:
        """Divide el texto en párrafos preservando bloques de código."""
        raw_paragraphs = text.split("\n\n")
        return [p.strip() for p in raw_paragraphs if p.strip()]

    def _split_large_paragraph(
        self,
        paragraph: str,
        page_number: int,
        book_id: str | None = None,
        start_index: int = 0,
    ) -> list[DocumentChunk]:
        """Divide un párrafo grande por oraciones cuando excede el límite."""
        sentences = paragraph.replace(". ", ".\n").split("\n")
        chunks: list[DocumentChunk] = []
        current = ""
        current_tokens = 0
        index = start_index

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            sent_tokens = len(self._tokenizer.encode(sentence))

            if current_tokens + sent_tokens > self._chunk_tokens and current:
                chunks.append(self._make_chunk(current, page_number, book_id, index))
                index += 1
                current = ""
                current_tokens = 0

            current = (current + " " + sentence).strip() if current else sentence
            current_tokens += sent_tokens

        if current.strip():
            chunks.append(self._make_chunk(current, page_number, book_id, index))

        return chunks

    def _overlap_text(self, text: str) -> str:
        """Devuelve las últimas N tokens del texto para solapamiento."""
        tokens = self._tokenizer.encode(text)
        if len(tokens) <= self._overlap_tokens:
            return text
        overlap_tokens = tokens[-self._overlap_tokens :]
        return self._tokenizer.decode(overlap_tokens)

    def _make_chunk(
        self,
        text: str,
        page_number: int,
        book_id: str | None,
        index: int,
    ) -> DocumentChunk:
        chunk_id = f"{book_id}-p{page_number}-c{index}" if book_id else f"p{page_number}-c{index}"
        return DocumentChunk(
            id=chunk_id,
            text=text,
            page_number=page_number,
            book_id=book_id,
        )
