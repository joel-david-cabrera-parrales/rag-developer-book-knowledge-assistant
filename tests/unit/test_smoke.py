"""Pruebas de humo del esqueleto: paquete importable y entrypoint funcional."""

import pytest

from devbook_rag import __version__
from devbook_rag.__main__ import main


def test_version_is_exposed() -> None:
    assert __version__ == "0.1.0"


def test_entrypoint_prints_banner(capsys: pytest.CaptureFixture[str]) -> None:
    main()
    out = capsys.readouterr().out
    assert "Developer Book Knowledge Assistant" in out
    assert __version__ in out
