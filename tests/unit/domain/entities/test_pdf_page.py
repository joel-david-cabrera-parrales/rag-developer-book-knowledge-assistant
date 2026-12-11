"""Pruebas unitarias para la entidad PdfPage."""

from dataclasses import FrozenInstanceError

import pytest

from devbook_rag.domain.entities import PdfPage


def test_pdf_page_creation_with_number_and_text() -> None:
    page = PdfPage(number=1, text="contenido de la pagina")

    assert page.number == 1
    assert page.text == "contenido de la pagina"


def test_pdf_page_is_frozen() -> None:
    page = PdfPage(number=1, text="texto")

    with pytest.raises(FrozenInstanceError):
        page.number = 2  # type: ignore[misc]


def test_pdf_page_equality_by_value() -> None:
    assert PdfPage(number=1, text="texto") == PdfPage(number=1, text="texto")
    assert PdfPage(number=1, text="texto") != PdfPage(number=2, text="texto")
    assert PdfPage(number=1, text="texto") != PdfPage(number=1, text="otro")


def test_pdf_page_hashable() -> None:
    page = PdfPage(number=1, text="texto")

    assert hash(page) == hash(PdfPage(number=1, text="texto"))


def test_pdf_page_repr_contains_fields() -> None:
    page = PdfPage(number=3, text="fragmento")

    representation = repr(page)

    assert "3" in representation
    assert "fragmento" in representation
