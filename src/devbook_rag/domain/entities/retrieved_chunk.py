"""Entidad que representa un fragmento recuperado por similitud."""

from __future__ import annotations

from dataclasses import dataclass

from devbook_rag.domain.entities.document_chunk import DocumentChunk


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Fragmento recuperado con su puntuación de similitud."""

    chunk: DocumentChunk
    score: float
