"""Pruebas unitarias para el puerto PDFParserPort."""

from pathlib import Path

import pytest

from devbook_rag.domain.entities import PdfPage
from devbook_rag.domain.ports import PDFParserPort, PDFParsingError


class FakePDFParser:
    """Fake que implementa PDFParserPort para validar el contrato."""

    def __init__(self, pages: list[PdfPage] | None = None, fail: bool = False) -> None:
        self._pages = pages or [
            PdfPage(number=1, text="pagina uno"),
            PdfPage(number=2, text="pagina dos"),
        ]
        self.fail = fail
        self.called_with: Path | None = None

    def extract_pages(self, pdf_path: Path) -> list[PdfPage]:
        self.called_with = pdf_path
        if self.fail:
            raise PDFParsingError("no se pudo leer el pdf")
        return self._pages


def test_pdf_parser_port_is_protocol() -> None:
    assert PDFParserPort.extract_pages is not None


def test_fake_pdf_parser_returns_pages() -> None:
    parser = FakePDFParser()
    pages = parser.extract_pages(Path("libro.pdf"))

    assert len(pages) == 2
    assert pages[0].number == 1
    assert pages[1].number == 2


def test_fake_pdf_parser_records_path() -> None:
    parser = FakePDFParser()
    parser.extract_pages(Path("mi_libro.pdf"))

    assert parser.called_with == Path("mi_libro.pdf")


def test_fake_pdf_parser_raises_on_failure() -> None:
    parser = FakePDFParser(fail=True)

    with pytest.raises(PDFParsingError):
        parser.extract_pages(Path("inexistente.pdf"))
