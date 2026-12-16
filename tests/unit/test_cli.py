"""Pruebas unitarias para el CLI (interfaz de línea de comandos)."""

import argparse
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from devbook_rag.__main__ import (
    _build_parser,
    _cmd_chat,
    _cmd_ingest,
    _cmd_reset,
    _silenciar_logs_de_red,
)
from devbook_rag.config.settings import Settings
from devbook_rag.container import Container
from devbook_rag.domain.entities import Citation, CitationsEvent, TokenEvent


def test_build_parser_has_required_subcommand() -> None:
    """El parser requiere un subcomando; invocarlo sin uno falla con código 2."""
    parser = _build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([])

    assert exc_info.value.code == 2


def test_build_parser_ingest_subcommand() -> None:
    """El subcomando ingest acepta pdf posicional opcional y --book-id."""
    parser = _build_parser()
    args = parser.parse_args(["ingest", "data/raw/book.pdf", "--book-id", "mi-libro"])

    assert args.comando == "ingest"
    assert args.pdf == "data/raw/book.pdf"
    assert args.book_id == "mi-libro"


def test_build_parser_chat_subcommand() -> None:
    """El subcomando chat acepta pregunta posicional, --top-k y --book-id."""
    parser = _build_parser()
    args = parser.parse_args(["chat", "¿Qué es BVA?", "--top-k", "5", "--book-id", "mi-libro"])

    assert args.comando == "chat"
    assert args.pregunta == "¿Qué es BVA?"
    assert args.top_k == 5
    assert args.book_id == "mi-libro"


def test_build_parser_reset_subcommand() -> None:
    """El subcomando reset acepta --force / -f."""
    parser = _build_parser()
    args = parser.parse_args(["reset", "--force"])

    assert args.comando == "reset"
    assert args.force is True


def test_ingest_pdf_inexistente_retorna_1(tmp_path: Path) -> None:
    """Al pasar un PDF que no existe, _cmd_ingest retorna 1 sin llamar al servicio."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    args = argparse.Namespace(pdf="no-existe.pdf", book_id=None)

    result = _cmd_ingest(args, container)

    assert result == 1


def test_ingest_pdf_desde_settings_retorna_0(tmp_path: Path) -> None:
    """Cuando el PDF viene de BOOK_PDF_PATH y el servicio indexa, retorna 0."""
    pdf_path = tmp_path / "libro.pdf"
    pdf_path.write_text("contenido falso")

    settings = Settings(
        qdrant_path=str(tmp_path / "qdrant"),
        book_pdf_path=str(pdf_path),
        book_id="mi-libro",
    )
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.ingest.return_value = 10

    args = argparse.Namespace(pdf=None, book_id="mi-libro")

    with patch.object(container, "ingestion_service", return_value=mock_service):
        result = _cmd_ingest(args, container)

    assert result == 0
    mock_service.ingest.assert_called_once()
    call_kwargs = mock_service.ingest.call_args.kwargs
    assert call_kwargs["book_id"] == "mi-libro"


def test_ingest_cero_fragmentos_retorna_1(tmp_path: Path) -> None:
    """Cuando el servicio indexa 0 fragmentos, _cmd_ingest retorna 1."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.ingest.return_value = 0

    args = argparse.Namespace(pdf="alguno.pdf", book_id=None)

    with patch.object(container, "ingestion_service", return_value=mock_service):
        result = _cmd_ingest(args, container)

    assert result == 1


def test_chat_retorna_0_con_citas(tmp_path: Path) -> None:
    """_cmd_chat retorna 0 cuando el servicio responde con éxito."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.stream_answer.return_value = [
        TokenEvent(text="Respuesta "),
        TokenEvent(text="de prueba"),
        CitationsEvent(
            citations=(Citation(page_number=42, text="texto de cita"),),
            retrieved_count=1,
        ),
    ]

    args = argparse.Namespace(pregunta="¿Qué es BVA?", top_k=4, book_id="mi-libro")

    with patch.object(container, "chat_service", return_value=mock_service):
        result = _cmd_chat(args, container)

    assert result == 0
    mock_service.stream_answer.assert_called_once_with("¿Qué es BVA?", top_k=4, book_id="mi-libro")


def test_chat_muestra_titulo_del_libro_en_fuentes(tmp_path: Path, capsys) -> None:
    """Si la cita trae título del libro, la CLI lo muestra junto a la página."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.stream_answer.return_value = [
        TokenEvent(text="Respuesta de prueba"),
        CitationsEvent(
            citations=(
                Citation(page_number=42, text="texto de cita", book_title="Software Testing"),
            ),
            retrieved_count=1,
        ),
    ]

    args = argparse.Namespace(pregunta="¿Qué es BVA?", top_k=4, book_id=None)

    with patch.object(container, "chat_service", return_value=mock_service):
        result = _cmd_chat(args, container)

    assert result == 0
    salida = capsys.readouterr().out
    assert "Software Testing — Página 42" in salida


def test_chat_sin_titulo_muestra_solo_la_pagina(tmp_path: Path, capsys) -> None:
    """Sin título configurado, la CLI muestra únicamente la página."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.stream_answer.return_value = [
        TokenEvent(text="Respuesta de prueba"),
        CitationsEvent(
            citations=(Citation(page_number=7, text="texto de cita"),),
            retrieved_count=1,
        ),
    ]

    args = argparse.Namespace(pregunta="¿Qué es BVA?", top_k=4, book_id=None)

    with patch.object(container, "chat_service", return_value=mock_service):
        result = _cmd_chat(args, container)

    assert result == 0
    salida = capsys.readouterr().out
    assert "[1] Página 7:" in salida


def test_chat_sin_top_k_usa_none(tmp_path: Path) -> None:
    """Cuando --top-k no se pasa, se envía None al servicio (usa settings)."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.stream_answer.return_value = [TokenEvent(text="respuesta")]

    args = argparse.Namespace(pregunta="¿Qué es BVA?", top_k=None, book_id=None)

    with patch.object(container, "chat_service", return_value=mock_service):
        result = _cmd_chat(args, container)

    assert result == 0
    mock_service.stream_answer.assert_called_once_with("¿Qué es BVA?", top_k=None, book_id=None)


def test_chat_exception_retorna_1(tmp_path: Path) -> None:
    """Cuando el servicio lanza excepción, _cmd_chat retorna 1."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.stream_answer.side_effect = RuntimeError("fallo de red")

    args = argparse.Namespace(pregunta="¿Qué es BVA?", top_k=None, book_id=None)

    with patch.object(container, "chat_service", return_value=mock_service):
        result = _cmd_chat(args, container)

    assert result == 1


def test_chat_imprime_la_respuesta_en_streaming(tmp_path: Path, capsys) -> None:
    """La CLI imprime los tokens y luego las fuentes con el conteo."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.stream_answer.return_value = [
        TokenEvent(text="Hola "),
        TokenEvent(text="mundo"),
        CitationsEvent(
            citations=(Citation(page_number=3, text="cita"),),
            retrieved_count=70,
        ),
    ]

    args = argparse.Namespace(pregunta="pregunta", top_k=70, book_id=None)

    with patch.object(container, "chat_service", return_value=mock_service):
        result = _cmd_chat(args, container)

    assert result == 0
    salida = capsys.readouterr().out
    assert "Hola mundo" in salida
    assert "Fuentes (1 de 70 fragmentos recuperados)" in salida


def test_chat_ordena_fuentes_por_pagina_y_colapsa_saltos(tmp_path: Path, capsys) -> None:
    """Las fuentes se listan por página y en una sola línea."""
    settings = Settings(qdrant_path=str(tmp_path / "qdrant"))
    container = Container(settings=settings)

    mock_service = MagicMock()
    mock_service.stream_answer.return_value = [
        TokenEvent(text="  respuesta"),
        CitationsEvent(
            citations=(
                Citation(page_number=99, text="texto\ncon saltos"),
                Citation(page_number=12, text="otro texto"),
            ),
            retrieved_count=2,
        ),
    ]

    args = argparse.Namespace(pregunta="pregunta", top_k=2, book_id=None)

    with patch.object(container, "chat_service", return_value=mock_service):
        result = _cmd_chat(args, container)

    assert result == 0
    salida = capsys.readouterr().out
    assert "--- Respuesta ---\nrespuesta" in salida
    assert "[1] Página 12: otro texto" in salida
    assert "[2] Página 99: texto con saltos" in salida


def test_logs_de_red_silenciados_salvo_en_debug() -> None:
    """httpx y httpcore no imprimen peticiones salvo que LOG_LEVEL sea DEBUG."""
    _silenciar_logs_de_red("INFO")
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING

    logging.getLogger("httpx").setLevel(logging.NOTSET)
    _silenciar_logs_de_red("DEBUG")
    assert logging.getLogger("httpx").level == logging.NOTSET


def test_reset_force_removes_qdrant_path(tmp_path: Path) -> None:
    """Al usar --force, el directorio de Qdrant se elimina."""
    qdrant_path = tmp_path / "qdrant_data"
    qdrant_path.mkdir(parents=True)
    (qdrant_path / "storage.sqlite").write_text("fake data")

    settings = Settings(qdrant_path=str(qdrant_path))
    container = Container(settings=settings)

    args = argparse.Namespace(force=True)

    result = _cmd_reset(args, container)

    assert result == 0
    assert not qdrant_path.exists()


def test_reset_without_force_and_no_confirmation_does_not_remove(
    tmp_path: Path,
) -> None:
    """Sin --force y respondiendo 'n', el directorio se conserva."""
    qdrant_path = tmp_path / "qdrant_data"
    qdrant_path.mkdir(parents=True)
    (qdrant_path / "storage.sqlite").write_text("fake data")

    settings = Settings(qdrant_path=str(qdrant_path))
    container = Container(settings=settings)

    args = argparse.Namespace(force=False)

    with patch("builtins.input", return_value="n"):
        result = _cmd_reset(args, container)

    assert result == 0
    assert qdrant_path.exists()


def test_reset_without_force_and_confirmation_removes(
    tmp_path: Path,
) -> None:
    """Sin --force pero respondiendo 'y', el directorio se elimina."""
    qdrant_path = tmp_path / "qdrant_data"
    qdrant_path.mkdir(parents=True)
    (qdrant_path / "storage.sqlite").write_text("fake data")

    settings = Settings(qdrant_path=str(qdrant_path))
    container = Container(settings=settings)

    args = argparse.Namespace(force=False)

    with patch("builtins.input", return_value="y"):
        result = _cmd_reset(args, container)

    assert result == 0
    assert not qdrant_path.exists()


def test_reset_nonexistent_path_does_not_fail(tmp_path: Path) -> None:
    """Si el directorio no existe, el comando no falla."""
    qdrant_path = tmp_path / "nonexistent"
    settings = Settings(qdrant_path=str(qdrant_path))
    container = Container(settings=settings)

    args = argparse.Namespace(force=True)

    result = _cmd_reset(args, container)

    assert result == 0
    assert not qdrant_path.exists()
