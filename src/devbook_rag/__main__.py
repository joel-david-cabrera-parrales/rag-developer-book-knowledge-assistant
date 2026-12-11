"""Punto de entrada del proyecto Developer Book Knowledge Assistant.

Interfaz de línea de comandos para ingesta y consulta sobre el libro indexado.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from devbook_rag import __version__
from devbook_rag.config.settings import Settings
from devbook_rag.container import Container


def _cmd_ingest(args: argparse.Namespace, container: Container) -> int:
    """Ejecuta la ingesta de un PDF."""
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"Error: el archivo no existe: {pdf_path}")
        return 1

    service = container.ingestion_service()
    try:
        count = service.ingest(pdf_path, book_id=args.book_id)
        print(f"Indexación completada: {count} fragmentos indexados.")
        return 0
    except Exception as exc:
        print(f"Error durante la ingesta: {exc}")
        return 1


def _cmd_chat(args: argparse.Namespace, container: Container) -> int:
    """Ejecuta una consulta de chat."""
    service = container.chat_service()
    try:
        answer = service.answer(args.pregunta, top_k=args.top_k, book_id=args.book_id)
        print("\n--- Respuesta ---")
        print(answer.text)
        if answer.citations:
            print("\n--- Fuentes ---")
            for i, citation in enumerate(answer.citations, start=1):
                print(f"[{i}] Página {citation.page_number}: {citation.text[:120]}...")
        return 0
    except Exception as exc:
        print(f"Error durante la consulta: {exc}")
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devbook",
        description="Developer Book Knowledge Assistant - RAG sobre bibliografía técnica.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"devbook {__version__}",
    )

    sub = parser.add_subparsers(dest="comando", required=True)

    # Subcomando: ingest
    p_ingest = sub.add_parser("ingest", help="Indexa un libro PDF en el vector store.")
    p_ingest.add_argument("pdf", help="Ruta al archivo PDF a indexar.")
    p_ingest.add_argument(
        "--book-id",
        default=None,
        help="Identificador del libro (opcional, para multi-libro en Fase 2).",
    )
    p_ingest.set_defaults(func=_cmd_ingest)

    # Subcomando: chat
    p_chat = sub.add_parser("chat", help="Haz una consulta sobre el libro indexado.")
    p_chat.add_argument("pregunta", help="Pregunta a hacer al asistente.")
    p_chat.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Número de fragmentos a recuperar (por defecto: 4).",
    )
    p_chat.add_argument(
        "--book-id",
        default=None,
        help="Restringir la búsqueda a un libro en particular (opcional).",
    )
    p_chat.set_defaults(func=_cmd_chat)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    settings = Settings()
    container = Container(settings=settings)

    sys.exit(args.func(args, container))


if __name__ == "__main__":
    main()
