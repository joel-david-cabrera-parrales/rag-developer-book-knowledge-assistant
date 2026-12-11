"""Contrato (puerto) para la generación de respuestas con un LLM."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable

from devbook_rag.domain.entities import LLMAnswer, LLMMessage


class LLMError(Exception):
    """Error al invocar el modelo generador."""


@runtime_checkable
class LLMPort(Protocol):
    """Puerto de generación de texto a partir de un contexto.

    El adapter envuelve el proveedor concreto (OpenAI, Ollama, etc.) y es
    responsable de respetar la temperatura baja exigida por el dominio.
    """

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> LLMAnswer:
        """Genera una respuesta completa (sin streaming).

        Args:
            messages: Historial de mensajes, incluyendo instrucciones y
                contexto recuperado.
            temperature: Temperatura de muestreo; baja para determinismo.

        Returns:
            Respuesta generada con sus citas.

        Raises:
            LLMError: Si el proveedor falla o no devuelve contenido.
        """
        ...

    def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> Iterator[str]:
        """Genera una respuesta por fragmentos (streaming).

        Args:
            messages: Historial de mensajes, incluyendo instrucciones y
                contexto recuperado.
            temperature: Temperatura de muestreo; baja para determinismo.

        Yields:
            Fragmentos de texto a medida que el proveedor los produce.

        Raises:
            LLMError: Si el proveedor falla durante la generación.
        """
        ...
