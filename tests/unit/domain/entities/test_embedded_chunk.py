"""Pruebas unitarias para la entidad EmbeddedChunk."""

from dataclasses import FrozenInstanceError

import pytest

from devbook_rag.domain.entities import DocumentChunk, EmbeddedChunk


def test_embedded_chunk_creation() -> None:
    chunk = DocumentChunk(id="c", text="texto", page_number=1)
    vector = (0.1, 0.2, 0.3)

    embedded = EmbeddedChunk(chunk=chunk, vector=vector)

    assert embedded.chunk is chunk
    assert embedded.vector == vector


def test_embedded_chunk_is_frozen() -> None:
    embedded = EmbeddedChunk(
        chunk=DocumentChunk(id="c", text="t", page_number=1),
        vector=(0.1, 0.2),
    )

    with pytest.raises(FrozenInstanceError):
        embedded.vector = (0.9, 0.9)  # type: ignore[misc]


def test_embedded_chunk_equality_by_value() -> None:
    chunk = DocumentChunk(id="c", text="t", page_number=1)

    assert EmbeddedChunk(chunk=chunk, vector=(0.1, 0.2)) == EmbeddedChunk(
        chunk=chunk, vector=(0.1, 0.2)
    )
    assert EmbeddedChunk(chunk=chunk, vector=(0.1, 0.2)) != EmbeddedChunk(
        chunk=chunk, vector=(0.9, 0.9)
    )
