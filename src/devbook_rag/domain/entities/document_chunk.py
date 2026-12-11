"""Entidad que representa un fragmento indexable de un libro."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """Fragmento de un libro con trazabilidad a su página."""

    id: str
    text: str
    page_number: int
    book_id: str | None = None
