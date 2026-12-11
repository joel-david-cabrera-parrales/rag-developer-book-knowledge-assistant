"""Pruebas unitarias para el adapter Ollama LLM (LLMPort)."""

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from devbook_rag.adapters.llm.ollama_llm_adapter import OllamaAdapter
from devbook_rag.config.settings import Settings
from devbook_rag.domain.entities import LLMMessage
from devbook_rag.domain.ports import LLMError


class TestOllamaAdapter:
    """Pruebas para OllamaAdapter."""

    @patch("devbook_rag.adapters.llm.ollama_llm_adapter.ollama.Client")
    def test_generate_returns_llm_answer(self, mock_client_class: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.chat.return_value = {"message": {"content": "respuesta generada"}}
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_chat_model="llama3.1:8b")
        adapter = OllamaAdapter(settings=settings)

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        answer = adapter.generate(messages, temperature=0.1)

        assert answer.text == "respuesta generada"
        assert answer.citations == ()

    @patch("devbook_rag.adapters.llm.ollama_llm_adapter.ollama.Client")
    def test_stream_yields_fragments(self, mock_client_class: MagicMock) -> None:
        mock_client = MagicMock()

        def fake_stream(**kwargs) -> Iterator[dict]:
            yield {"message": {"content": "fragmento "}}
            yield {"message": {"content": "de texto"}}

        mock_client.chat.side_effect = fake_stream
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_chat_model="llama3.1:8b")
        adapter = OllamaAdapter(settings=settings)

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        fragments = list(adapter.stream(messages, temperature=0.1))

        assert fragments == ["fragmento ", "de texto"]

    @patch("devbook_rag.adapters.llm.ollama_llm_adapter.ollama.Client")
    def test_generate_raises_on_error(self, mock_client_class: MagicMock) -> None:
        import ollama

        mock_client = MagicMock()
        mock_client.chat.side_effect = ollama.ResponseError("connection error", status_code=500)
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_chat_model="llama3.1:8b")
        adapter = OllamaAdapter(settings=settings)

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        with pytest.raises(LLMError):
            adapter.generate(messages, temperature=0.1)

    @patch("devbook_rag.adapters.llm.ollama_llm_adapter.ollama.Client")
    def test_stream_raises_on_error(self, mock_client_class: MagicMock) -> None:
        import ollama

        mock_client = MagicMock()
        mock_client.chat.side_effect = ollama.ResponseError("connection error", status_code=500)
        mock_client_class.return_value = mock_client

        settings = Settings(ollama_chat_model="llama3.1:8b")
        adapter = OllamaAdapter(settings=settings)

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        with pytest.raises(LLMError):
            list(adapter.stream(messages, temperature=0.1))
