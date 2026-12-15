"""Pruebas unitarias de la capa de presentacion de la interfaz web."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from app.ui.sources import build_source_elements, citation_label
from app.ui.streaming import stream_events_to_message
from devbook_rag.domain.entities import (
    ChatEvent,
    Citation,
    CitationsEvent,
    TokenEvent,
)


@dataclass
class FakeText:
    """Elemento de texto falso: crear un `cl.Text` real exige contexto de Chainlit."""

    name: str
    content: str
    display: str


class FakeMessage:
    """Mensaje falso con la misma interfaz que usa la capa de streaming."""

    def __init__(self) -> None:
        self.tokens: list[str] = []
        self.elements: list[Any] = []
        self.updates = 0

    async def stream_token(self, token: str) -> None:
        self.tokens.append(token)

    async def update(self) -> None:
        self.updates += 1


def _events(*items: ChatEvent) -> Iterator[ChatEvent]:
    yield from items


def test_citation_label_includes_book_title() -> None:
    citation = Citation(page_number=42, text="texto", book_title="Software Testing")

    assert citation_label(citation) == "Software Testing — Página 42"


def test_citation_label_without_book_title() -> None:
    citation = Citation(page_number=7, text="texto")

    assert citation_label(citation) == "Página 7"


def test_build_source_elements_creates_side_elements() -> None:
    citations = (
        Citation(page_number=42, text="texto uno", book_title="Software Testing"),
        Citation(page_number=45, text="texto dos", book_title="Software Testing"),
    )

    elements = build_source_elements(citations, element_factory=FakeText)

    assert elements == [
        FakeText(name="Software Testing — Página 42", content="texto uno", display="side"),
        FakeText(name="Software Testing — Página 45", content="texto dos", display="side"),
    ]


async def test_stream_events_to_message_streams_tokens_and_attaches_sources() -> None:
    message = FakeMessage()
    citations = (Citation(page_number=42, text="texto de cita", book_title="Software Testing"),)
    events = _events(
        TokenEvent(text="hola"),
        TokenEvent(text=" mundo"),
        CitationsEvent(citations=citations),
    )

    text, received = await stream_events_to_message(message, events, element_factory=FakeText)

    assert message.tokens == ["hola", " mundo"]
    assert text == "hola mundo"
    assert received == citations
    assert message.elements == [
        FakeText(name="Software Testing — Página 42", content="texto de cita", display="side")
    ]
    assert message.updates == 1


async def test_stream_events_to_message_without_citations_attaches_nothing() -> None:
    message = FakeMessage()
    events = _events(
        TokenEvent(text="Esta información no se encuentra en el libro proporcionado"),
        CitationsEvent(citations=()),
    )

    text, received = await stream_events_to_message(message, events, element_factory=FakeText)

    assert text == "Esta información no se encuentra en el libro proporcionado"
    assert received == ()
    assert message.elements == []
    assert message.updates == 1
