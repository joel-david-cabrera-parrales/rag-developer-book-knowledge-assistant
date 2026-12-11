"""Pruebas unitarias para la entidad LLMAnswer."""

from dataclasses import FrozenInstanceError

import pytest

from devbook_rag.domain.entities import Citation, LLMAnswer


def test_llm_answer_creation_without_citations() -> None:
    answer = LLMAnswer(text="respuesta sintetizada")

    assert answer.text == "respuesta sintetizada"
    assert answer.citations == ()


def test_llm_answer_creation_with_citations() -> None:
    citation = Citation(page_number=3, text="texto fuente")
    answer = LLMAnswer(text="respuesta", citations=(citation,))

    assert answer.text == "respuesta"
    assert answer.citations == (citation,)
    assert answer.citations[0].page_number == 3


def test_llm_answer_is_frozen() -> None:
    answer = LLMAnswer(text="respuesta")

    with pytest.raises(FrozenInstanceError):
        answer.text = "otra"  # type: ignore[misc]


def test_llm_answer_equality_by_value() -> None:
    assert LLMAnswer(text="respuesta") == LLMAnswer(text="respuesta")
    assert LLMAnswer(text="respuesta") != LLMAnswer(text="otra")
