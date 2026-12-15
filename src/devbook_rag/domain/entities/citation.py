"""Entidad que representa una cita o evidencia de una respuesta."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Citation:
    """Evidencia (libro + página + texto) que respalda una respuesta."""

    page_number: int
    text: str
    book_title: str | None = None
