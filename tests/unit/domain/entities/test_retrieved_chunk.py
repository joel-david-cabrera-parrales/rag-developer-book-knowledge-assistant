"""Pruebas unitarias para la entidad RetrievedChunk."""

from dataclasses import FrozenInstanceError

import pytest

from devbook_rag.domain.entities import DocumentChunk, RetrievedChunk


def test_retrieved_chunk_creation() -> None:
    chunk = DocumentChunk(id="c", text="texto recuperado", page_number=4)

    retrieved = RetrievedChunk(chunk=chunk, score=0.85)

    assert retrieved.chunk is chunk
    assert retrieved.score == 0.85


def test_retrieved_chunk_is_frozen() -> None:
    retrieved = RetrievedChunk(
        chunk=DocumentChunk(id="c", text="t", page_number=1),
        score=0.5,
    )

    with pytest.raises(FrozenInstanceError):
        retrieved.score = 1.0  # type: ignore[misc]


def test_retrieved_chunk_equality_by_value() -> None:
    chunk = DocumentChunk(id="c", text="t", page_number=1)

    assert RetrievedChunk(chunk=chunk, score=0.5) == RetrievedChunk(chunk=chunk, score=0.5)
    assert RetrievedChunk(chunk=chunk, score=0.5) != RetrievedChunk(chunk=chunk, score=0.9)
