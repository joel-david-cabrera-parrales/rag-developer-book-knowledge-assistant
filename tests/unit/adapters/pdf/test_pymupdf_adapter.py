"""Pruebas unitarias para el adapter PyMuPDF (PDFParserPort)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from devbook_rag.adapters.pdf.pymupdf_adapter import PyMuPDFAdapter
from devbook_rag.domain.ports import PDFParsingError


class TestPyMuPDFAdapter:
    """Pruebas para PyMuPDFAdapter."""

    @patch("devbook_rag.adapters.pdf.pymupdf_adapter.fitz.open")
    @patch("devbook_rag.adapters.pdf.pymupdf_adapter.Path.exists", return_value=True)
    def test_extract_pages_returns_pages_with_number_and_text(
        self,
        mock_exists: MagicMock,
        mock_fitz_open: MagicMock,
    ) -> None:
        mock_page = MagicMock()
        mock_page.number = 0
        mock_page.get_text.return_value = "contenido pagina uno"

        mock_doc = MagicMock()
        mock_doc.__iter__.return_value = iter([mock_page])
        mock_fitz_open.return_value = mock_doc

        adapter = PyMuPDFAdapter()

        pages = adapter.extract_pages(Path("libro.pdf"))

        assert len(pages) == 1
        assert pages[0].number == 1
        assert pages[0].text == "contenido pagina uno"
        mock_fitz_open.assert_called_once_with("libro.pdf")
        mock_doc.close.assert_called_once()

    @patch("devbook_rag.adapters.pdf.pymupdf_adapter.fitz.open")
    @patch("devbook_rag.adapters.pdf.pymupdf_adapter.Path.exists", return_value=True)
    def test_extract_pages_preserves_page_order(
        self,
        mock_exists: MagicMock,
        mock_fitz_open: MagicMock,
    ) -> None:
        mock_page1 = MagicMock()
        mock_page1.number = 0
        mock_page1.get_text.return_value = "primera"

        mock_page2 = MagicMock()
        mock_page2.number = 1
        mock_page2.get_text.return_value = "segunda"

        mock_doc = MagicMock()
        mock_doc.__iter__.return_value = iter([mock_page1, mock_page2])
        mock_fitz_open.return_value = mock_doc

        adapter = PyMuPDFAdapter()

        pages = adapter.extract_pages(Path("libro.pdf"))

        numbers = [p.number for p in pages]
        assert numbers == [1, 2]

    def test_extract_pages_raises_on_missing_file(self) -> None:
        adapter = PyMuPDFAdapter()

        with pytest.raises(PDFParsingError):
            adapter.extract_pages(Path("archivo_inexistente.pdf"))
