"""Construccion de los elementos de Chainlit que muestran las fuentes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import chainlit as cl

from devbook_rag.domain.entities import Citation

ElementFactory = Callable[..., Any]


def citation_label(citation: Citation) -> str:
    """Etiqueta legible de una cita: libro y pagina."""
    if citation.book_title:
        return f"{citation.book_title} — Página {citation.page_number}"
    return f"Página {citation.page_number}"


def build_source_elements(
    citations: Sequence[Citation],
    *,
    element_factory: ElementFactory = cl.Text,
) -> list[Any]:
    """Convierte citas en elementos de texto que se abren al lado del mensaje.

    Args:
        citations: Citas de la respuesta.
        element_factory: Fabrica de elementos; por defecto `cl.Text`. Se puede
            sustituir en pruebas, porque crear un elemento real exige un
            contexto de Chainlit activo.
    """
    return [
        element_factory(
            name=citation_label(citation),
            content=citation.text,
            display="side",
        )
        for citation in citations
    ]
