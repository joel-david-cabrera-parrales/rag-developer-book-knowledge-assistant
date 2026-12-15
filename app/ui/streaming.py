"""Consumo de los eventos de chat y envio a un mensaje de Chainlit."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any, Protocol

import chainlit as cl

from app.ui.sources import ElementFactory, build_source_elements
from devbook_rag.domain.entities import ChatEvent, Citation, CitationsEvent, TokenEvent

_SENTINEL = object()


class StreamMessage(Protocol):
    """Mensaje de Chainlit capaz de recibir tokens y elementos."""

    elements: list[Any]

    async def stream_token(self, token: str) -> None: ...

    async def update(self) -> None: ...


async def stream_events_to_message(
    message: StreamMessage,
    events: Iterator[ChatEvent],
    *,
    element_factory: ElementFactory = cl.Text,
) -> tuple[str, tuple[Citation, ...]]:
    """Emite los tokens en el mensaje y adjunta las citas del evento final.

    El iterador de eventos es sincrono y bloqueante (los adapters de LLM lo
    son), asi que cada paso se ejecuta en un hilo para no bloquear el bucle
    de eventos de la interfaz.

    Args:
        message: Mensaje de Chainlit ya enviado.
        events: Eventos producidos por `ChatService.stream_answer`.
        element_factory: Fabrica de elementos para las fuentes.

    Returns:
        El texto completo recibido y las citas del evento final.
    """
    iterator = iter(events)
    fragments: list[str] = []
    citations: tuple[Citation, ...] = ()

    while True:
        event = await asyncio.to_thread(next, iterator, _SENTINEL)
        if event is _SENTINEL:
            break
        if isinstance(event, TokenEvent):
            fragments.append(event.text)
            await message.stream_token(event.text)
        elif isinstance(event, CitationsEvent):
            citations = event.citations

    if citations:
        message.elements = build_source_elements(citations, element_factory=element_factory)
    await message.update()

    return "".join(fragments), citations
