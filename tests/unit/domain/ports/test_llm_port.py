"""Pruebas unitarias para el puerto LLMPort."""

import pytest

from devbook_rag.domain.entities import LLMAnswer, LLMMessage
from devbook_rag.domain.ports import LLMError, LLMPort


class FakeLLM:
    """Fake que implementa LLMPort para validar el contrato."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.generate_calls: list[tuple[list[LLMMessage], float]] = []
        self.stream_calls: list[tuple[list[LLMMessage], float]] = []

    def generate(self, messages: list[LLMMessage], *, temperature: float = 0.1) -> LLMAnswer:
        self.generate_calls.append((messages, temperature))
        if self.fail:
            raise LLMError("fallo al generar respuesta")
        return LLMAnswer(text="respuesta generada")

    def stream(self, messages: list[LLMMessage], *, temperature: float = 0.1):
        self.stream_calls.append((messages, temperature))
        if self.fail:
            raise LLMError("fallo al generar streaming")
        yield "fragmento "
        yield "de texto"


def test_llm_port_exposes_methods() -> None:
    assert LLMPort.generate is not None
    assert LLMPort.stream is not None


def test_fake_llm_generate() -> None:
    llm = FakeLLM()
    messages = [LLMMessage(role="user", content="pregunta")]

    answer = llm.generate(messages, temperature=0.1)

    assert answer.text == "respuesta generada"
    assert answer.citations == ()
    assert len(llm.generate_calls) == 1
    assert llm.generate_calls[0][1] == 0.1


def test_fake_llm_stream_yields_fragments() -> None:
    llm = FakeLLM()
    messages = [LLMMessage(role="user", content="pregunta")]

    fragments = list(llm.stream(messages))

    assert fragments == ["fragmento ", "de texto"]


def test_fake_llm_raises_on_failure() -> None:
    llm = FakeLLM(fail=True)
    messages = [LLMMessage(role="user", content="pregunta")]

    with pytest.raises(LLMError):
        llm.generate(messages)

    with pytest.raises(LLMError):
        list(llm.stream(messages))
