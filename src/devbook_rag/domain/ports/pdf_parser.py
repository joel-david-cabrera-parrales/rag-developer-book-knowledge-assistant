"""Contrato (puerto) para la extracción de texto desde archivos PDF."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from devbook_rag.domain.entities import PdfPage


class PDFParsingError(Exception):
    """Error al abrir o extraer texto de un PDF."""


@runtime_checkable
class PDFParserPort(Protocol):
    """Puerto de extracción de texto que preserva la relación texto-página.

    Los adapters concretos (por ejemplo, un wrapper de PyMuPDF) implementan
    este contrato sin exponer tipos de la librería al resto del dominio.
    """

    def extract_pages(self, pdf_path: Path) -> Sequence[PdfPage]:
        """Extrae el texto de cada página del PDF en orden.

        Args:
            pdf_path: Ruta al archivo PDF a procesar.

        Returns:
            Páginas del documento con su número real (1-based) y su texto.

        Raises:
            PDFParsingError: Si el archivo no existe, está corrupto o no se
                puede leer.
        """
        ...
