"""Pruebas unitarias para el CLI (interfaz de línea de comandos)."""

import argparse
from pathlib import Path
from unittest.mock import patch

from devbook_rag.__main__ import _cmd_reset
from devbook_rag.config.settings import Settings
from devbook_rag.container import Container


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