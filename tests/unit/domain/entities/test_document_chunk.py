"""Pruebas unitarias para la entidad DocumentChunk."""

from dataclasses import FrozenInstanceError

import pytest

from devbook_rag.domain.entities import DocumentChunk


def test_document_chunk_creation() -> None:
    chunk = DocumentChunk(
        id="chunk-1",
        text="contenido del fragmento",
        page_number=5,
        book_id="libro-testing",
    )

    assert chunk.id == "chunk-1"
    assert chunk.text == "contenido del fragmento"
    assert chunk.page_number == 5
    assert chunk.book_id == "libro-testing"


def test_document_chunk_book_id_is_optional() -> None:
    chunk = DocumentChunk(
        id="chunk-2",
        text="fragmento sin libro",
        page_number=10,
    )

    assert chunk.book_id is None


def test_document_chunk_is_frozen() -> None:
    chunk = DocumentChunk(id="c", text="t", page_number=1)

    with pytest.raises(FrozenInstanceError):
        chunk.page_number = 2  # type: ignore[misc]


def test_document_chunk_equality_by_value() -> None:
    assert DocumentChunk(id="c", text="t", page_number=1, book_id="b") == DocumentChunk(
        id="c", text="t", page_number=1, book_id="b"
    )

    assert DocumentChunk(id="c", text="t", page_number=1) != DocumentChunk(
        id="c", text="t", page_number=2
    )
