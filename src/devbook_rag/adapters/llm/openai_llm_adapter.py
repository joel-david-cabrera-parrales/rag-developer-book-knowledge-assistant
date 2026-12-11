"""Adapter de LLM basado en OpenAI.

Implementa :class:`devbook_rag.domain.ports.llm.LLMPort`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from openai import APIError as OpenAIAPIError
from openai import OpenAI

from devbook_rag.config.settings import Settings
from devbook_rag.domain.entities import LLMAnswer, LLMMessage
from devbook_rag.domain.ports import LLMError


class OpenAIAdapter:
    """Genera respuestas usando el modelo configurado en Settings de OpenAI."""

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        client: OpenAI | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self._settings = settings
        self._model = model or settings.openai_chat_model
        self._max_output_tokens = max_output_tokens or settings.llm_max_output_tokens
        self._client = client or OpenAI(api_key=settings.openai_api_key)

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> LLMAnswer:
        """Genera una respuesta completa (sin streaming)."""
        try:
            openai_messages: list[Any] = [{"role": m.role, "content": m.content} for m in messages]
            response = self._client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                temperature=temperature,
                max_tokens=self._max_output_tokens,
            )
            content = response.choices[0].message.content or ""
            return LLMAnswer(text=content)
        except OpenAIAPIError as exc:
            raise LLMError(f"Error de la API de OpenAI al generar respuesta: {exc}") from exc

    def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> Iterator[str]:
        """Genera una respuesta por fragmentos (streaming)."""
        try:
            openai_messages: list[Any] = [{"role": m.role, "content": m.content} for m in messages]
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                temperature=temperature,
                max_tokens=self._max_output_tokens,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                content = delta.content or ""
                if content:
                    yield content
        except OpenAIAPIError as exc:
            raise LLMError(f"Error de la API de OpenAI en streaming: {exc}") from exc
