"""Pruebas unitarias para la entidad Citation."""

from dataclasses import FrozenInstanceError

import pytest

from devbook_rag.domain.entities import Citation


def test_citation_creation() -> None:
    citation = Citation(page_number=12, text="texto citado")

    assert citation.page_number == 12
    assert citation.text == "texto citado"


def test_citation_book_title_is_optional() -> None:
    citation = Citation(page_number=3, text="texto")

    assert citation.book_title is None

    con_titulo = Citation(page_number=3, text="texto", book_title="Software Testing")

    assert con_titulo.book_title == "Software Testing"


def test_citation_is_frozen() -> None:
    citation = Citation(page_number=1, text="texto")

    with pytest.raises(FrozenInstanceError):
        citation.page_number = 2  # type: ignore[misc]


def test_citation_equality_by_value() -> None:
    assert Citation(page_number=1, text="texto") == Citation(page_number=1, text="texto")
    assert Citation(page_number=1, text="texto") != Citation(page_number=2, text="texto")
