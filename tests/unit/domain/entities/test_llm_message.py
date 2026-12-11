"""Pruebas unitarias para la entidad LLMMessage."""

from dataclasses import FrozenInstanceError
from typing import Literal

import pytest

from devbook_rag.domain.entities import LLMMessage


@pytest.mark.parametrize(
    "role",
    ["system", "user", "assistant"],
)
def test_llm_message_accepts_valid_roles(role: Literal["system", "user", "assistant"]) -> None:
    message = LLMMessage(role=role, content="contenido")

    assert message.role == role
    assert message.content == "contenido"


def test_llm_message_is_frozen() -> None:
    message = LLMMessage(role="user", content="pregunta")

    with pytest.raises(FrozenInstanceError):
        message.content = "otra"  # type: ignore[misc]


def test_llm_message_equality_by_value() -> None:
    assert LLMMessage(role="user", content="hola") == LLMMessage(role="user", content="hola")
    assert LLMMessage(role="user", content="hola") != LLMMessage(role="assistant", content="hola")
