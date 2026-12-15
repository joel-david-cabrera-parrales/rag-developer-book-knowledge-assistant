"""Interfaz web (Chainlit) del Developer Book Knowledge Assistant.

Arranque local (no exponer en red):

    chainlit run app/main.py --host 127.0.0.1 --port 8000

La app consume `ChatService.stream_answer` a traves del contenedor de
dependencias: la logica de abstención y de citas vive en el servicio, no aqui.
"""

from __future__ import annotations

import atexit
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import chainlit as cl  # noqa: E402

from app.ui.streaming import stream_events_to_message  # noqa: E402
from devbook_rag.config.settings import Settings  # noqa: E402
from devbook_rag.container import Container  # noqa: E402
from devbook_rag.domain.ports import EmbeddingError, LLMError, VectorStoreError  # noqa: E402

logger = logging.getLogger(__name__)

_container: Container | None = None

_DOMAIN_ERRORS = (EmbeddingError, LLMError, VectorStoreError)


def get_container() -> Container:
    """Devuelve el contenedor de dependencias del proceso, creandolo una sola vez."""
    global _container
    if _container is None:
        _container = Container(settings=Settings())
        atexit.register(close_container)
    return _container


def close_container() -> None:
    """Libera los recursos del contenedor (por ejemplo, el lock de Qdrant)."""
    global _container
    if _container is not None:
        _container.close()
        _container = None


@cl.on_chat_start
async def on_chat_start() -> None:
    """Valida la configuracion al abrir el chat y avisa si falta algo."""
    try:
        get_container()
    except ValueError as exc:
        await cl.Message(content=f"Error de configuración: {exc}").send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Responde la pregunta en streaming y adjunta las fuentes utilizadas."""
    try:
        service = get_container().chat_service()
    except ValueError as exc:
        await cl.Message(content=f"Error de configuración: {exc}").send()
        return

    answer = cl.Message(content="")
    await answer.send()

    try:
        await stream_events_to_message(answer, service.stream_answer(message.content))
    except _DOMAIN_ERRORS as exc:
        await answer.stream_token(f"\n\nError: {exc}")
        await answer.update()
    except Exception:
        # Frontera de la interfaz: un fallo inesperado se registra completo y
        # se muestra al usuario como error generico, sin filtrar detalles.
        logger.exception("Fallo inesperado durante la respuesta en streaming")
        await answer.stream_token("\n\nError inesperado al generar la respuesta.")
        await answer.update()
