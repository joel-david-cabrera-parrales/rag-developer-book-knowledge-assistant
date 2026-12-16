"""Pruebas unitarias para ChatService."""

from collections.abc import Iterator, Sequence

from devbook_rag.domain.entities import (
    CitationsEvent,
    DocumentChunk,
    LLMAnswer,
    LLMMessage,
    RetrievedChunk,
    TokenEvent,
)
from devbook_rag.services.chat_service import ChatService


class FakeLLM:
    """Fake que implementa LLMPort para tests de chat."""

    def __init__(self) -> None:
        self.messages_received: list[list[LLMMessage]] = []
        self.temperatures: list[float] = []
        self.answer = LLMAnswer(text="respuesta generada", citations=())

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> LLMAnswer:
        self.messages_received.append(list(messages))
        self.temperatures.append(temperature)
        return self.answer

    def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> Iterator[str]:
        yield "fragmento"


class FakeRetrievalService:
    """Fake que simula RetrievalService para tests de chat."""

    def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
        self._results = results or []
        self.queries: list[str] = []

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        book_id: str | None = None,
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        return self._results

    def best_score(self, retrieved: Sequence[RetrievedChunk]) -> float:
        return max((r.score for r in retrieved), default=0.0)


class TestChatService:
    """Pruebas para ChatService."""

    def test_answer_returns_llm_response(
        self,
        settings,
    ) -> None:
        chunk = DocumentChunk(id="c1", text="concepto de testing", page_number=12)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("¿Qué es testing?")

        assert answer.text == "respuesta generada"
        assert retrieval.queries == ["¿Qué es testing?"]

    def test_answer_includes_context_in_prompt(
        self,
        settings,
    ) -> None:
        chunk = DocumentChunk(id="c1", text="concepto de testing", page_number=12)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        service.answer("¿Qué es testing?")

        assert len(llm.messages_received) == 1
        prompt = llm.messages_received[0]
        system_messages = [m for m in prompt if m.role == "system"]
        assert len(system_messages) == 1
        assert "concepto de testing" in system_messages[0].content

    def test_answer_includes_page_citations(
        self,
        settings,
    ) -> None:
        chunk = DocumentChunk(id="c1", text="concepto de testing", page_number=12)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("¿Qué es testing?")

        assert len(answer.citations) == 1
        assert answer.citations[0].page_number == 12
        assert answer.citations[0].text == "concepto de testing"

    def test_answer_abstains_when_no_context(
        self,
        settings,
    ) -> None:
        retrieval = FakeRetrievalService(results=[])
        llm = FakeLLM()
        llm.answer = LLMAnswer(
            text="Esta información no se encuentra en el libro proporcionado",
            citations=(),
        )

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("¿Sobre tema ausente?")

        assert "no se encuentra en el libro" in answer.text
        assert answer.citations == ()

    def test_answer_uses_low_temperature(
        self,
        settings,
    ) -> None:
        chunk = DocumentChunk(id="c1", text="contexto", page_number=1)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        service.answer("pregunta")

        assert all(t <= 0.1 for t in llm.temperatures)

    def test_answer_includes_system_instructions(
        self,
        settings,
    ) -> None:
        chunk = DocumentChunk(id="c1", text="contexto", page_number=1)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        service.answer("pregunta")

        messages = llm.messages_received[0]
        system_messages = [m for m in messages if m.role == "system"]
        assert len(system_messages) == 1
        content = system_messages[0].content.lower()
        assert "no inventes" in content or "alucin" in content or "contexto" in content

    def test_answer_abstains_below_relevance_threshold(
        self,
        settings,
    ) -> None:
        settings.min_relevance_score = 0.9
        chunk = DocumentChunk(id="c1", text="contexto debil", page_number=1)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.1)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("pregunta")

        assert answer.text == settings.abstention_message
        assert answer.citations == ()
        assert len(llm.messages_received) == 0

    def test_answer_abstains_with_citations_empty_when_chunks_exist(
        self,
        settings,
    ) -> None:
        settings.min_relevance_score = 0.95
        chunk = DocumentChunk(id="c1", text="contexto", page_number=5)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.5)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("pregunta")

        assert answer.text == settings.abstention_message
        assert answer.citations == ()

    def test_answer_abstains_when_llm_returns_abstention_phrase(
        self,
        settings,
    ) -> None:
        """Si el LLM responde con la frase de abstención, las citas van vacías."""
        chunk = DocumentChunk(id="c1", text="contexto", page_number=5)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()
        llm.answer = LLMAnswer(
            text=settings.abstention_message,
            citations=(),
        )

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("pregunta")

        assert answer.text == settings.abstention_message
        assert answer.citations == ()

    def test_stream_yields_fragments(
        self,
        settings,
    ) -> None:
        chunk = DocumentChunk(id="c1", text="contexto", page_number=1)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        fragments = list(service.stream("pregunta"))

        assert fragments == ["fragmento"]

    def test_citations_include_book_title_from_settings(
        self,
        settings,
    ) -> None:
        """Las citas incluyen el título del libro configurado en Settings."""
        settings.book_title = "Software Testing"
        chunk = DocumentChunk(id="c1", text="concepto de testing", page_number=12)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("¿Qué es testing?")

        assert answer.citations[0].book_title == "Software Testing"

    def test_citations_have_no_book_title_when_not_configured(
        self,
        settings,
    ) -> None:
        """Sin BOOK_TITLE configurado, las citas no inventan un título."""
        chunk = DocumentChunk(id="c1", text="concepto de testing", page_number=12)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("¿Qué es testing?")

        assert answer.citations[0].book_title is None

    def test_answer_abstains_when_llm_adds_text_after_newline(
        self,
        settings,
    ) -> None:
        """Si el modelo añade texto tras un salto de línea, sigue siendo abstención."""
        chunk = DocumentChunk(id="c1", text="contexto", page_number=5)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()
        llm.answer = LLMAnswer(
            text=(
                f"{settings.abstention_message}\n\nNo hay información sobre ese tema en el libro."
            ),
            citations=(),
        )

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("pregunta")

        assert answer.citations == ()

    def test_answer_abstains_with_uppercase_and_final_punctuation(
        self,
        settings,
    ) -> None:
        """Variaciones de mayúsculas y puntuación final siguen siendo abstención."""
        chunk = DocumentChunk(id="c1", text="contexto", page_number=5)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()
        llm.answer = LLMAnswer(
            text=settings.abstention_message.upper() + ".",
            citations=(),
        )

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("pregunta")

        assert answer.citations == ()

    def test_answer_keeps_citations_when_abstention_is_a_word_prefix(
        self,
        settings,
    ) -> None:
        """Si el mensaje es solo prefijo de otra palabra, no es abstención."""
        chunk = DocumentChunk(id="c1", text="contexto", page_number=5)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()
        llm.answer = LLMAnswer(
            text=f"{settings.abstention_message}s adicionales",
            citations=(),
        )

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("pregunta")

        assert len(answer.citations) == 1

    def test_answer_keeps_citations_when_phrase_is_not_at_start(
        self,
        settings,
    ) -> None:
        """Si la frase aparece en medio de la respuesta, no es abstención."""
        chunk = DocumentChunk(id="c1", text="contexto", page_number=5)
        retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()
        llm.answer = LLMAnswer(
            text=f"Según el libro: {settings.abstention_message}",
            citations=(),
        )

        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        answer = service.answer("pregunta")

        assert len(answer.citations) == 1


class StreamingLLM(FakeLLM):
    """Fake de LLMPort que emite fragmentos configurables en streaming."""

    def __init__(self, fragments: list[str]) -> None:
        super().__init__()
        self.fragments = fragments
        self.stream_messages: list[list[LLMMessage]] = []

    def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
    ) -> Iterator[str]:
        self.stream_messages.append(list(messages))
        yield from self.fragments


class TestChatServiceStreamAnswer:
    """Pruebas de ChatService.stream_answer (eventos de token y de citas)."""

    def _service(
        self,
        settings,
        *,
        results: list[RetrievedChunk] | None = None,
        fragments: list[str] | None = None,
    ) -> tuple[ChatService, StreamingLLM]:
        retrieval = FakeRetrievalService(results=results or [])
        llm = StreamingLLM(fragments or ["hola", " mundo"])
        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )
        return service, llm

    def _retrieved(self, score: float = 0.9) -> list[RetrievedChunk]:
        chunk = DocumentChunk(id="c1", text="concepto de testing", page_number=12)
        return [RetrievedChunk(chunk=chunk, score=score)]

    def test_stream_answer_emits_tokens_then_citations(self, settings) -> None:
        service, _ = self._service(settings, results=self._retrieved())

        events = list(service.stream_answer("¿Qué es testing?"))

        assert events[:-1] == [TokenEvent(text="hola"), TokenEvent(text=" mundo")]
        final = events[-1]
        assert isinstance(final, CitationsEvent)
        assert len(final.citations) == 1
        assert final.citations[0].page_number == 12
        assert final.citations[0].text == "concepto de testing"

    def test_stream_answer_includes_book_title(self, settings) -> None:
        settings.book_title = "Software Testing"
        service, _ = self._service(settings, results=self._retrieved())

        events = list(service.stream_answer("pregunta"))

        final = events[-1]
        assert isinstance(final, CitationsEvent)
        assert final.citations[0].book_title == "Software Testing"

    def test_stream_answer_abstains_without_calling_llm_when_no_results(self, settings) -> None:
        service, llm = self._service(settings, results=[])

        events = list(service.stream_answer("pregunta"))

        assert events == [
            TokenEvent(text=settings.abstention_message),
            CitationsEvent(citations=()),
        ]
        assert llm.stream_messages == []

    def test_stream_answer_abstains_below_relevance_threshold(self, settings) -> None:
        settings.min_relevance_score = 0.9
        service, llm = self._service(settings, results=self._retrieved(score=0.1))

        events = list(service.stream_answer("pregunta"))

        assert events == [
            TokenEvent(text=settings.abstention_message),
            CitationsEvent(citations=()),
        ]
        assert llm.stream_messages == []

    def test_stream_answer_final_citations_empty_when_model_abstains(self, settings) -> None:
        service, _ = self._service(
            settings,
            results=self._retrieved(),
            fragments=[settings.abstention_message],
        )

        events = list(service.stream_answer("pregunta"))

        assert events[0] == TokenEvent(text=settings.abstention_message)
        assert events[-1] == CitationsEvent(citations=(), retrieved_count=1)

    def test_stream_answer_detects_abstention_across_fragments(self, settings) -> None:
        """La abstención se evalúa sobre el texto acumulado, no por fragmento."""
        mitad = len(settings.abstention_message) // 2
        service, _ = self._service(
            settings,
            results=self._retrieved(),
            fragments=[settings.abstention_message[:mitad], settings.abstention_message[mitad:]],
        )

        events = list(service.stream_answer("pregunta"))

        assert events[-1] == CitationsEvent(citations=(), retrieved_count=1)

    def test_stream_answer_includes_context_in_prompt(self, settings) -> None:
        service, llm = self._service(settings, results=self._retrieved())

        list(service.stream_answer("pregunta"))

        assert len(llm.stream_messages) == 1
        system_messages = [m for m in llm.stream_messages[0] if m.role == "system"]
        assert "concepto de testing" in system_messages[0].content


class TestChatServiceCitasUsadas:
    """Solo se citan las fuentes que el modelo marca como usadas."""

    def _service(
        self,
        settings,
        retrieved: list[RetrievedChunk],
        texto: str,
    ) -> ChatService:
        retrieval = FakeRetrievalService(results=retrieved)
        llm = FakeLLM()
        llm.answer = LLMAnswer(text=texto, citations=())
        return ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

    def _retrieved(self, paginas_scores: list[tuple[int, float]]) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk=DocumentChunk(id=f"c{i}", text=f"texto {i}", page_number=pagina),
                score=score,
            )
            for i, (pagina, score) in enumerate(paginas_scores, start=1)
        ]

    def test_solo_cita_los_fragmentos_marcados(self, settings) -> None:
        """Con k alto, solo se cita el fragmento que el modelo marcó."""
        retrieved = self._retrieved([(10, 0.9), (20, 0.8), (30, 0.7)])
        service = self._service(settings, retrieved, "Según el libro, el concepto es este [F2].")

        answer = service.answer("pregunta")

        assert len(answer.citations) == 1
        assert answer.citations[0].page_number == 20
        assert answer.retrieved_count == 3

    def test_marcadores_multiples_conservan_orden_de_relevancia(self, settings) -> None:
        retrieved = self._retrieved([(10, 0.9), (20, 0.8), (30, 0.7)])
        service = self._service(settings, retrieved, "Primero [F3] y después [F1].")

        answer = service.answer("pregunta")

        assert [c.page_number for c in answer.citations] == [10, 30]

    def test_marcadores_fuera_de_rango_se_ignoran(self, settings) -> None:
        """Un número inexistente no inventa citas: se usa el respaldo."""
        retrieved = self._retrieved([(10, 0.9), (20, 0.5)])
        service = self._service(settings, retrieved, "Respuesta con marca inventada [F9].")

        answer = service.answer("pregunta")

        assert [c.page_number for c in answer.citations] == [10]

    def test_sin_marcadores_filtra_por_score_relativo(self, settings) -> None:
        retrieved = self._retrieved([(10, 0.9), (20, 0.5), (30, 0.4)])
        service = self._service(settings, retrieved, "respuesta generada")

        answer = service.answer("pregunta")

        assert [c.page_number for c in answer.citations] == [10]

    def test_respaldo_aplica_el_tope_de_citas(self, settings) -> None:
        retrieved = self._retrieved([(i, 0.9) for i in range(1, 9)])
        service = self._service(settings, retrieved, "respuesta sin marcas")

        answer = service.answer("pregunta")

        assert len(answer.citations) == settings.citation_max_sources

    def test_deduplica_fragmentos_de_la_misma_pagina(self, settings) -> None:
        retrieved = self._retrieved([(12, 0.9), (12, 0.85), (20, 0.8)])
        service = self._service(settings, retrieved, "Usa [F1] y [F2].")

        answer = service.answer("pregunta")

        assert [c.page_number for c in answer.citations] == [12]

    def test_modo_retrieved_conserva_todas_las_recuperadas(self, settings) -> None:
        settings.citation_mode = "retrieved"
        retrieved = self._retrieved([(10, 0.9), (20, 0.8), (30, 0.7)])
        service = self._service(settings, retrieved, "respuesta sin marcas")

        answer = service.answer("pregunta")

        assert len(answer.citations) == 3

    def test_prompt_pide_marcar_los_fragmentos_usados(self, settings) -> None:
        retrieval = FakeRetrievalService(results=self._retrieved([(10, 0.9)]))
        llm = FakeLLM()
        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        service.answer("pregunta")

        system_messages = [m for m in llm.messages_received[0] if m.role == "system"]
        assert "[F<n>]" in system_messages[0].content

    def test_stream_answer_solo_cita_los_marcados(self, settings) -> None:
        retrieval = FakeRetrievalService(results=self._retrieved([(10, 0.9), (20, 0.8)]))
        llm = StreamingLLM(["Según el libro ", "el concepto es este [F2]."])
        service = ChatService(
            retrieval_service=retrieval,  # type: ignore[arg-type]
            llm=llm,
            settings=settings,
        )

        events = list(service.stream_answer("pregunta"))

        final = events[-1]
        assert isinstance(final, CitationsEvent)
        assert [c.page_number for c in final.citations] == [20]
