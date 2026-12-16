"""Entidad que representa la respuesta generada por el LLM."""

from __future__ import annotations

from dataclasses import dataclass

from devbook_rag.domain.entities.citation import Citation


@dataclass(frozen=True, slots=True)
class LLMAnswer:
    """Respuesta generada por el LLM junto a sus citas."""

    text: str
    citations: tuple[Citation, ...] = ()
    retrieved_count: int = 0
