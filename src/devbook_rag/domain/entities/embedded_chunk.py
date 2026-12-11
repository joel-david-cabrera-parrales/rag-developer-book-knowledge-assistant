"""Entidad que vincula un fragmento con su representación vectorial."""

from __future__ import annotations

from dataclasses import dataclass

from devbook_rag.domain.entities.document_chunk import DocumentChunk


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """Fragmento junto a su vector de embedding."""

    chunk: DocumentChunk
    vector: tuple[float, ...]
