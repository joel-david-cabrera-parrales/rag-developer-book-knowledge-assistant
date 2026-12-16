"""Punto de entrada del proyecto Developer Book Knowledge Assistant.

Interfaz de línea de comandos para ingesta, consulta y gestión del proyecto.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from devbook_rag import __version__
from devbook_rag.config.settings import Settings
from devbook_rag.container import Container
from devbook_rag.domain.entities import Citation, CitationsEvent, TokenEvent

logger = logging.getLogger(__name__)


def _silenciar_logs_de_red(log_level: str) -> None:
    """Evita que httpx y httpcore impriman cada petición HTTP en la salida.

    Esas líneas aparecen antes de la respuesta y la ensucian. Solo se
    conservan cuando el nivel de logging es DEBUG.
    """
    if log_level.upper() == "DEBUG":
        return
    for nombre in ("httpx", "httpcore"):
        logging.getLogger(nombre).setLevel(logging.WARNING)


def _cmd_ingest(args: argparse.Namespace, container: Container) -> int:
    """Ejecuta la ingesta de un PDF."""
    pdf_path = Path(args.pdf) if args.pdf else Path(container.settings.book_pdf_path or "")
    if not pdf_path or not pdf_path.exists():
        print(f"Error: el archivo no existe: {pdf_path}")
        return 1

    try:
        service = container.ingestion_service()

        def _progreso(actual: int, total: int) -> None:
            print(f"\r[{actual}/{total}] Procesando página...", end="", flush=True)

        count = service.ingest(pdf_path, book_id=args.book_id, callback=_progreso)
        print()  # Nueva línea después del progreso
        if count == 0:
            print("Advertencia: no se indexó ningún fragmento.")
            return 1
        print(f"Indexación completada: {count} fragmentos indexados.")
        return 0
    except Exception as exc:
        if container.settings.log_level.upper() == "DEBUG":
            import traceback

            traceback.print_exc()
        else:
            print(f"Error durante la ingesta: {exc}")
        return 1


def _cmd_chat(args: argparse.Namespace, container: Container) -> int:
    """Ejecuta una consulta de chat mostrando la respuesta en streaming."""
    try:
        service = container.chat_service()
        print("\n--- Respuesta ---")
        citations: tuple[Citation, ...] = ()
        retrieved_count = 0
        imprimio = False
        for event in service.stream_answer(
            args.pregunta,
            top_k=args.top_k,
            book_id=args.book_id,
        ):
            if isinstance(event, TokenEvent):
                texto = event.text if imprimio else event.text.lstrip(" ")
                if texto:
                    print(texto, end="", flush=True)
                    imprimio = True
            elif isinstance(event, CitationsEvent):
                citations = event.citations
                retrieved_count = event.retrieved_count
        print()
        if citations:
            encabezado = "\n--- Fuentes ---"
            if retrieved_count:
                encabezado = (
                    f"\n--- Fuentes ({len(citations)} de "
                    f"{retrieved_count} fragmentos recuperados) ---"
                )
            print(encabezado)
            ordenadas = sorted(citations, key=lambda c: c.page_number)
            for i, citation in enumerate(ordenadas, start=1):
                text = " ".join(citation.text.split())
                if len(text) > 120:
                    text = text[:117] + "..."
                titulo = f"{citation.book_title} — " if citation.book_title else ""
                print(f"[{i}] {titulo}Página {citation.page_number}: {text}")
        return 0
    except Exception as exc:
        if container.settings.log_level.upper() == "DEBUG":
            import traceback

            traceback.print_exc()
        else:
            print(f"Error durante la consulta: {exc}")
        return 1


def _cmd_reset(args: argparse.Namespace, container: Container) -> int:
    """Elimina el índice vectorial embebido de Qdrant."""
    qdrant_path = Path(container.settings.qdrant_path)

    if not qdrant_path.exists():
        print(f"[INFO] No hay índice vectorial en: {qdrant_path}")
        return 0

    if not args.force:
        print(f"⚠️  Esto eliminará todo el índice vectorial en: {qdrant_path}")
        confirm = input("¿Estás seguro? [y/N]: ").strip().lower()
        if confirm not in ("y", "yes", "s", "si"):
            print("Operación cancelada.")
            return 0

    try:
        shutil.rmtree(qdrant_path)
        print(f"✅ Índice vectorial eliminado: {qdrant_path}")
        return 0
    except Exception as exc:
        print(f"Error al eliminar el índice vectorial: {exc}")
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
    p_ingest.add_argument(
        "pdf",
        nargs="?",
        default=None,
        help="Ruta al archivo PDF a indexar. Si se omite, se usa BOOK_PDF_PATH del .env.",
    )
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
        default=None,
        help="Número de fragmentos a recuperar (por defecto: RETRIEVAL_TOP_K del .env).",
    )
    p_chat.add_argument(
        "--book-id",
        default=None,
        help="Restringir la búsqueda a un libro en particular (opcional).",
    )
    p_chat.set_defaults(func=_cmd_chat)

    # Subcomando: reset
    p_reset = sub.add_parser(
        "reset",
        aliases=["clear"],
        help="Elimina el índice vectorial embebido de Qdrant.",
    )
    p_reset.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Elimina sin pedir confirmación.",
    )
    p_reset.set_defaults(func=_cmd_reset)

    return parser


def main() -> None:
    try:
        settings = Settings()
    except ValueError as exc:
        print(f"Error de configuración: {exc}")
        sys.exit(1)

    logging.basicConfig(
        level=getattr(
            logging,
            settings.log_level.upper(),
            logging.INFO,
        )
    )
    _silenciar_logs_de_red(settings.log_level)
    parser = _build_parser()
    args = parser.parse_args()

    container = Container(settings=settings)

    try:
        sys.exit(args.func(args, container))
    finally:
        container.close()


if __name__ == "__main__":
    main()
