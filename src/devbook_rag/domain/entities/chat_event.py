"""Eventos emitidos por el servicio de chat durante una respuesta en streaming."""

from __future__ import annotations

from dataclasses import dataclass

from devbook_rag.domain.entities.citation import Citation


@dataclass(frozen=True, slots=True)
class TokenEvent:
    """Fragmento de texto de la respuesta en streaming."""

    text: str


@dataclass(frozen=True, slots=True)
class CitationsEvent:
    """Evento final con las citas que respaldan la respuesta.

    Llega con la tupla vacía cuando el servicio se abstiene.
    """

    citations: tuple[Citation, ...] = ()


ChatEvent = TokenEvent | CitationsEvent
