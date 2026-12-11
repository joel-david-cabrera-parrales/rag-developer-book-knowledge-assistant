"""Pruebas unitarias para el puerto EmbeddingPort."""

import pytest

from devbook_rag.domain.ports import EmbeddingError, EmbeddingPort


class FakeEmbedding:
    """Fake que implementa EmbeddingPort para validar el contrato."""

    def __init__(self, dimensions: int = 3, fail: bool = False) -> None:
        self.dimensions = dimensions
        self.fail = fail
        self.documents_called: list[list[str]] = []
        self.query_called: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.documents_called.append(texts)
        if self.fail:
            raise EmbeddingError("fallo al vectorizar documentos")
        return [(0.1, 0.2, 0.3) for _ in texts]

    def embed_query(self, text: str) -> tuple[float, ...]:
        self.query_called.append(text)
        if self.fail:
            raise EmbeddingError("fallo al vectorizar consulta")
        return (0.1, 0.2, 0.3)


def test_embedding_port_exposes_dimensions() -> None:
    assert EmbeddingPort.dimensions is not None


def test_fake_embedding_embed_documents() -> None:
    fake = FakeEmbedding(dimensions=3)
    vectors = fake.embed_documents(["texto uno", "texto dos"])

    assert len(vectors) == 2
    assert vectors[0] == (0.1, 0.2, 0.3)
    assert fake.documents_called == [["texto uno", "texto dos"]]


def test_fake_embedding_embed_query() -> None:
    fake = FakeEmbedding(dimensions=3)
    vector = fake.embed_query("consulta del usuario")

    assert vector == (0.1, 0.2, 0.3)
    assert fake.query_called == ["consulta del usuario"]


def test_fake_embedding_raises_on_failure() -> None:
    fake = FakeEmbedding(dimensions=3, fail=True)

    with pytest.raises(EmbeddingError):
        fake.embed_documents(["texto"])

    with pytest.raises(EmbeddingError):
        fake.embed_query("consulta")
