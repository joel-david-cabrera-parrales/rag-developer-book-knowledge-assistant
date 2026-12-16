"""Servicio de chat RAG con control estricto de alucinación.

Orquesta el flujo: recuperar contexto → construir prompt estricto → generar
respuesta con citas obligatorias. Depende únicamente de los puertos del
dominio.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

from devbook_rag.config.settings import Settings
from devbook_rag.domain.entities import (
    ChatEvent,
    Citation,
    CitationsEvent,
    LLMAnswer,
    LLMMessage,
    RetrievedChunk,
    TokenEvent,
)
from devbook_rag.domain.ports import LLMPort
from devbook_rag.services.retrieval_service import RetrievalService

SYSTEM_PROMPT = """Eres un asistente técnico especializado en literatura de programación.
Responde ÚNICAMENTE utilizando el contexto proporcionado a continuación.
No inventes información, no asumas conocimientos externos y no afirmes nada
que no esté respaldado por el texto del libro.

Instrucciones estrictas:
1. Si la respuesta no se encuentra en el contexto, responde exactamente:
   "{abstention_message}"
2. Cada afirmación debe ir acompañada de la página del libro donde aparece.
3. Usa Markdown para formatear (negritas, listas, bloques de código).
4. No mezcles versiones de librerías ni inventes sintaxis.
5. Responde de manera detallada y exhaustiva, explica con ejemplos, desarrolla cada punto a fondo.
6. Cada vez que uses información de un fragmento, escribe justo después la referencia
   en el formato [F<n>], por ejemplo [F3], donde <n> es el número del fragmento tal
   como aparece en el contexto. Usa solo números de fragmentos que existan en el
   contexto y nunca inventes referencias.

Contexto del libro:
{context}
"""

# Marcadores con los que el modelo señala qué fragmentos usó: [F3], [F3, F4]
# o [Fragmento 3]. Se aceptan dentro de cualquier grupo entre corchetes.
_MARKER_GROUP = re.compile(r"\[([^\[\]]{1,120})\]")
_MARKER_ITEM = re.compile(r"(?:fragmento|f)\s*[-:]?\s*(\d+)", re.IGNORECASE)


class ChatService:
    """Genera respuestas a partir del contexto recuperado del libro.

    Responsabilidades (RF06, RF07, RF08, RF09):
    - Responder únicamente con base en el contexto recuperado.
    - Abstenerse explícitamente si la información no está en el libro.
    - Incluir citas con número de página obligatorias.
    - Soportar Markdown estructurado en la salida.
    - Soportar streaming de respuesta (RF09).
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm: LLMPort,
        settings: Settings,
    ) -> None:
        self._retrieval = retrieval_service
        self._llm = llm
        self._settings = settings

    def _abstention_message(self) -> str:
        return self._settings.abstention_message

    @staticmethod
    def _normalizar_texto(texto: str) -> str:
        """Normaliza un texto para comparación.

        Colapsa espacios y saltos de línea, pasa a minúsculas y quita la
        puntuación final, de modo que el mensaje de abstención se reconozca
        aunque el modelo añada texto después en otra línea.
        """
        import string

        compactado = " ".join(texto.split())
        return compactado.lower().rstrip(string.punctuation).strip()

    def _es_abstencion(self, texto: str) -> bool:
        """Determina si un texto es una respuesta de abstención.

        Compara de forma normalizada (minúsculas, sin puntuación final) y
        tolera que el modelo agregue texto adicional tras el mensaje base.
        Evita falsos positivos cuando el mensaje es prefijo de otra palabra.
        """
        mensaje = self._normalizar_texto(self._abstention_message())
        contenido = self._normalizar_texto(texto)
        if contenido == mensaje:
            return True
        if contenido.startswith(mensaje):
            resto = contenido[len(mensaje) :]
            return resto == "" or resto[0] in " .,;:!?"
        return False

    def _retrieve_or_abstain(
        self,
        question: str,
        *,
        top_k: int | None = None,
        book_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Recupera los fragmentos relevantes para la pregunta.

        Devuelve una lista vacía cuando el servicio debe abstenerse sin llamar
        al modelo: no hay resultados o el mejor score está por debajo del
        umbral de relevancia (protege contra alucinaciones y ahorra tokens).
        """
        retrieved = list(self._retrieval.search(question, top_k=top_k, book_id=book_id))
        if not retrieved:
            return []
        if self._retrieval.best_score(retrieved) < self._settings.min_relevance_score:
            return []
        return retrieved

    def _build_citations(self, retrieved: Sequence[RetrievedChunk]) -> tuple[Citation, ...]:
        """Construye las citas obligatorias a partir del contexto recuperado."""
        return tuple(
            Citation(
                page_number=r.chunk.page_number,
                text=r.chunk.text,
                book_title=self._settings.book_title,
            )
            for r in retrieved
        )

    def _fragment_references(self, texto: str) -> list[int]:
        """Extrae los números de fragmento que el modelo marcó en la respuesta."""
        indices: list[int] = []
        for grupo in _MARKER_GROUP.findall(texto):
            for numero in _MARKER_ITEM.findall(grupo):
                indice = int(numero)
                if indice not in indices:
                    indices.append(indice)
        return indices

    def _fallback_chunks(self, retrieved: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Respaldo sin marcas: filtra por score relativo al mejor y aplica el tope."""
        if not retrieved:
            return []
        mejor = max(r.score for r in retrieved)
        umbral = max(
            self._settings.min_relevance_score,
            mejor * self._settings.citation_score_ratio,
        )
        seleccionados = [r for r in retrieved if r.score >= umbral]
        if not seleccionados:
            seleccionados = [max(retrieved, key=lambda r: r.score)]
        return seleccionados[: self._settings.citation_max_sources]

    @staticmethod
    def _dedupe_by_page(retrieved: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Conserva el primer fragmento de cada página."""
        vistos: set[int] = set()
        salida: list[RetrievedChunk] = []
        for r in retrieved:
            pagina = r.chunk.page_number
            if pagina in vistos:
                continue
            vistos.add(pagina)
            salida.append(r)
        return salida

    def _select_citations(
        self,
        retrieved: Sequence[RetrievedChunk],
        answer_text: str,
    ) -> tuple[Citation, ...]:
        """Citas de las fuentes efectivamente usadas en la respuesta."""
        if self._settings.citation_mode == "retrieved":
            return self._build_citations(retrieved)

        indices = [i for i in self._fragment_references(answer_text) if 1 <= i <= len(retrieved)]
        if indices:
            usados = [retrieved[i - 1] for i in sorted(indices)]
        else:
            usados = self._fallback_chunks(retrieved)
        return self._build_citations(self._dedupe_by_page(usados))

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        book_id: str | None = None,
    ) -> LLMAnswer:
        """Responde una pregunta usando el contexto del libro.

        Args:
            question: Pregunta del usuario.
            top_k: Número de fragmentos a recuperar.
            book_id: Si se indica, restringe la búsqueda a ese libro.

        Returns:
            Respuesta generada con citas obligatorias.
        """
        retrieved = self._retrieve_or_abstain(question, top_k=top_k, book_id=book_id)
        if not retrieved:
            return LLMAnswer(text=self._abstention_message(), citations=())

        context = self._build_context(retrieved)
        messages = self._build_messages(question, context)

        answer = self._llm.generate(messages, temperature=self._settings.llm_temperature)

        # Si el modelo respondió absteniendo, no incluir citas.
        # Comparación normalizada para tolerar variaciones de puntuación,
        # mayúsculas y texto adicional tras el mensaje de abstención.
        if self._es_abstencion(answer.text):
            return LLMAnswer(text=answer.text, citations=())

        # Enriquecer con citas obligatorias basadas en el contexto recuperado
        citations = self._select_citations(retrieved, answer.text)

        return LLMAnswer(
            text=answer.text,
            citations=citations,
            retrieved_count=len(retrieved),
        )

    def stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        book_id: str | None = None,
    ) -> Iterator[str]:
        """Genera una respuesta por fragmentos (streaming), RF09."""
        retrieved = self._retrieve_or_abstain(question, top_k=top_k, book_id=book_id)
        if not retrieved:
            yield self._abstention_message()
            return

        context = self._build_context(retrieved)
        messages = self._build_messages(question, context)

        yield from self._llm.stream(messages, temperature=self._settings.llm_temperature)

    def stream_answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        book_id: str | None = None,
    ) -> Iterator[ChatEvent]:
        """Genera la respuesta en streaming junto con sus citas (RF07, RF09).

        Emite un :class:`TokenEvent` por cada fragmento de texto y cierra con un
        :class:`CitationsEvent`. El evento final llega con las citas vacías
        cuando el servicio se abstiene: sin resultados, por debajo del umbral de
        relevancia o porque el modelo respondió absteniendo.

        Args:
            question: Pregunta del usuario.
            top_k: Número de fragmentos a recuperar.
            book_id: Si se indica, restringe la búsqueda a ese libro.

        Yields:
            Eventos de token y, al final, el evento de citas.
        """
        retrieved = self._retrieve_or_abstain(question, top_k=top_k, book_id=book_id)
        if not retrieved:
            yield TokenEvent(text=self._abstention_message())
            yield CitationsEvent(citations=())
            return

        context = self._build_context(retrieved)
        messages = self._build_messages(question, context)

        fragments: list[str] = []
        for fragment in self._llm.stream(messages, temperature=self._settings.llm_temperature):
            fragments.append(fragment)
            yield TokenEvent(text=fragment)

        # La abstención del modelo solo se conoce al final: se evalúa sobre el
        # texto acumulado para no adjuntar citas a una respuesta de abstención.
        if self._es_abstencion("".join(fragments)):
            yield CitationsEvent(citations=(), retrieved_count=len(retrieved))
            return

        yield CitationsEvent(
            citations=self._select_citations(retrieved, "".join(fragments)),
            retrieved_count=len(retrieved),
        )

    def _build_context(self, retrieved: Sequence[RetrievedChunk]) -> str:
        """Construye el bloque de contexto a partir de los fragmentos."""
        blocks = []
        for i, r in enumerate(retrieved, start=1):
            blocks.append(f"[Fragmento {i} - Página {r.chunk.page_number}]\n{r.chunk.text}")
        return "\n\n---\n\n".join(blocks)

    def _build_messages(
        self,
        question: str,
        context: str,
    ) -> list[LLMMessage]:
        """Construye los mensajes para el LLM con prompt estricto.

        El contexto va solo en el system prompt para evitar duplicarlo
        en el mensaje de usuario y ahorrar tokens (RNF02).
        """
        system_prompt = SYSTEM_PROMPT.format(
            abstention_message=self._abstention_message(), context=context
        )
        user_prompt = f"""Pregunta del usuario: {question}

Responde basándote únicamente en el contexto anterior y cita las páginas
correspondientes."""
        return [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]
