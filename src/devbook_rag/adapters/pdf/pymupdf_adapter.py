"""Adapter de PDF basado en PyMuPDF (fitz).

Implementa :class:`devbook_rag.domain.ports.pdf_parser.PDFParserPort`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import fitz

from devbook_rag.domain.entities import PdfPage
from devbook_rag.domain.ports import PDFParsingError


class PyMuPDFAdapter:
    """Extrae texto de un PDF preservando la relación texto-página."""

    def extract_pages(self, pdf_path: str | Path) -> Sequence[PdfPage]:
        """Extrae el texto de cada página del PDF en orden.

        Args:
            pdf_path: Ruta al archivo PDF a procesar.

        Returns:
            Páginas del documento con su número real (1-based) y su texto.

        Raises:
            PDFParsingError: Si el archivo no existe o no se puede leer.
        """
        path = Path(pdf_path)

        if not path.exists():
            raise PDFParsingError(f"El archivo no existe: {path}")

        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise PDFParsingError(f"No se pudo abrir el PDF: {path}") from exc

        try:
            pages: list[PdfPage] = []
            for page in doc:
                text = page.get_text()
                pages.append(
                    PdfPage(
                        number=page.number + 1,
                        text=text,
                    )
                )
            return pages
        finally:
            doc.close()
