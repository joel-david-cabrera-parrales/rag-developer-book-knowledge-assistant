"""Adapter de LLM basado en Ollama.

Implementa :class:`devbook_rag.domain.ports.llm.LLMPort`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import ollama

from devbook_rag.config.settings import Settings
from devbook_rag.domain.entities import LLMAnswer, LLMMessage
from devbook_rag.domain.ports import LLMError


class OllamaAdapter:
    """Genera respuestas usando un modelo de Ollama."""

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        host: str | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self._settings = settings
        self._model = model or settings.ollama_chat_model
        self._host = host or settings.ollama_host
        self._max_output_tokens = max_output_tokens or settings.llm_max_output_tokens
        self._client = ollama.Client(host=self._host)

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> LLMAnswer:
        """Genera una respuesta completa (sin streaming)."""
        try:
            response = self._client.chat(
                model=self._model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                stream=False,
                options={
                    "temperature": temperature,
                    "num_predict": self._max_output_tokens,
                },
            )
            content = response["message"]["content"] or ""
            return LLMAnswer(text=content)
        except ollama.ResponseError as exc:
            raise LLMError(f"Error de Ollama al generar respuesta: {exc}") from exc
        except Exception as exc:
            raise LLMError(f"Error inesperado con Ollama al generar respuesta: {exc}") from exc

    def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> Iterator[str]:
        """Genera una respuesta por fragmentos (streaming)."""
        try:
            stream = self._client.chat(
                model=self._model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                stream=True,
                options={
                    "temperature": temperature,
                    "num_predict": self._max_output_tokens,
                },
            )
            for chunk in stream:
                content = chunk.get("message", {}).get("content", "") or ""
                if content:
                    yield content
        except ollama.ResponseError as exc:
            raise LLMError(f"Error de Ollama en streaming: {exc}") from exc
        except Exception as exc:
            raise LLMError(f"Error inesperado con Ollama en streaming: {exc}") from exc
