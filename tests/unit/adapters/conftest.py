"""Fakes y fixtures compartidos para pruebas de adapters."""

from __future__ import annotations

import pytest

from devbook_rag.domain.entities import (
    DocumentChunk,
    EmbeddedChunk,
    LLMMessage,
    PdfPage,
)


@pytest.fixture
def sample_pages() -> list[PdfPage]:
    return [
        PdfPage(number=1, text="pagina uno"),
        PdfPage(number=2, text="pagina dos"),
        PdfPage(number=3, text=""),
    ]


@pytest.fixture
def sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(id="c1", text="texto uno", page_number=1, book_id="libro"),
        DocumentChunk(id="c2", text="texto dos", page_number=2, book_id="libro"),
    ]


@pytest.fixture
def sample_embedded_chunks(sample_chunks: list[DocumentChunk]) -> list[EmbeddedChunk]:
    return [
        EmbeddedChunk(chunk=sample_chunks[0], vector=(0.1, 0.2, 0.3)),
        EmbeddedChunk(chunk=sample_chunks[1], vector=(0.4, 0.5, 0.6)),
    ]


@pytest.fixture
def sample_messages() -> list[LLMMessage]:
    return [
        LLMMessage(role="system", content="instrucciones"),
        LLMMessage(role="user", content="pregunta"),
    ]
