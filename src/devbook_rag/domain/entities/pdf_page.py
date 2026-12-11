"""Entidad que representa una página extraída de un PDF."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PdfPage:
    """Página de un PDF con su número real (1-based)."""

    number: int
    text: str
