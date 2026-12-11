"""Pruebas unitarias para el adapter OpenAI LLM (LLMPort)."""

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from devbook_rag.adapters.llm.openai_llm_adapter import OpenAIAdapter
from devbook_rag.domain.entities import LLMMessage
from devbook_rag.domain.ports import LLMError


class TestOpenAIAdapter:
    """Pruebas para OpenAIAdapter."""

    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_generate_returns_llm_answer(self, mock_openai: MagicMock, settings) -> None:
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "respuesta generada"
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        mock_openai.return_value = mock_client

        adapter = OpenAIAdapter(settings=settings, model="gpt-4o-mini")

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        answer = adapter.generate(messages, temperature=0.1)

        assert answer.text == "respuesta generada"
        assert answer.citations == ()

    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_stream_yields_fragments(self, mock_openai: MagicMock, settings) -> None:
        mock_client = MagicMock()

        def fake_stream(**kwargs) -> Iterator[MagicMock]:
            chunk1 = MagicMock()
            chunk1.choices[0].delta.content = "fragmento "
            chunk2 = MagicMock()
            chunk2.choices[0].delta.content = "de texto"
            yield chunk1
            yield chunk2

        mock_client.chat.completions.create.side_effect = fake_stream
        mock_openai.return_value = mock_client

        adapter = OpenAIAdapter(settings=settings, model="gpt-4o-mini")

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        fragments = list(adapter.stream(messages, temperature=0.1))

        assert fragments == ["fragmento ", "de texto"]

    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_generate_raises_on_api_error(self, mock_openai: MagicMock, settings) -> None:
        from openai import APIError

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = APIError(
            "api error", request=MagicMock(), body=None
        )
        mock_openai.return_value = mock_client

        adapter = OpenAIAdapter(settings=settings, model="gpt-4o-mini")

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        with pytest.raises(LLMError):
            adapter.generate(messages, temperature=0.1)

    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_stream_raises_on_api_error(self, mock_openai: MagicMock, settings) -> None:
        from openai import APIError

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = APIError(
            "api error", request=MagicMock(), body=None
        )
        mock_openai.return_value = mock_client

        adapter = OpenAIAdapter(settings=settings, model="gpt-4o-mini")

        messages = [
            LLMMessage(role="system", content="instrucciones"),
            LLMMessage(role="user", content="pregunta"),
        ]

        with pytest.raises(LLMError):
            list(adapter.stream(messages, temperature=0.1))

    @patch("devbook_rag.adapters.llm.openai_llm_adapter.OpenAI")
    def test_generate_passes_max_tokens(self, mock_openai: MagicMock, settings) -> None:
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "respuesta"
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        mock_openai.return_value = mock_client

        adapter = OpenAIAdapter(settings=settings, model="gpt-4o-mini", max_output_tokens=256)

        messages = [LLMMessage(role="user", content="pregunta")]
        adapter.generate(messages, temperature=0.1)

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 256
