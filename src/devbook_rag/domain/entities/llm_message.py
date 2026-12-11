"""Entidad que representa un mensaje del historial de conversación."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """Mensaje enviado al LLM con su rol."""

    role: Literal["system", "user", "assistant"]
    content: str
