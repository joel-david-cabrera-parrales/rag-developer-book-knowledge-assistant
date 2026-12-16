# ESPECIFICACIÓN TÉCNICA Y ALCANCE DE PROYECTO
## Sistema RAG de Asistencia Técnica: *Developer Book Knowledge Assistant*

> **Nota de alcance (2026-12-15):** la Fase 1 se entrega con interfaz de línea de comandos (`devbook`). La interfaz web de la Fase 2 está por definir: se descartó Chainlit por estar archivado, sin mantenimiento y por no funcionar con la pila actual del proyecto.

---

### 1. Planteamiento del Problema

* **Contexto:** Durante el flujo de trabajo de desarrollo de software, la consulta a modelos de lenguaje (LLMs) generalistas presenta una alta tasa de **alucinaciones técnicas**: inventan sintaxis, mezclan versiones de librerías y afirman patrones de diseño inexistentes.
* **Dolor actual:** La fuente de verdad más confiable reside en libros técnicos y literatura especializada; sin embargo, buscar, leer y sintetizar manualmente información en libros de más de 200 páginas toma demasiado tiempo e interrumpe el flujo cognitivo del desarrollador.
* **Problema a resolver:** Falta de un mecanismo automatizado, rápido y determinista que extraiga respuestas conceptuales y prácticas directamente de la bibliografía técnica de confianza, garantizando que el modelo **no invente** y respalde cada afirmación con la página exacta del texto.

---

### 2. Objetivos del Proyecto

#### 2.1. Objetivo General
Desarrollar una aplicación RAG (*Retrieval-Augmented Generation*) especializada en literatura técnica para desarrolladores, capaz de procesar libros de programación en formato PDF, recuperar fragmentos precisos y generar respuestas sintetizadas con **cero alucinaciones** y **trazabilidad completa a la fuente original**.

#### 2.2. Objetivos Específicos
1. Construir un pipeline de ingesta capaz de procesar un libro técnico en PDF (iniciando con un libro de *Software Testing* de ~200 páginas), preservando metadatos críticos como el número de página.
2. Implementar una estrategia de segmentación (*chunking*) que conserve la integridad de explicaciones técnicas, fragmentos de código y listas estructuradas.
3. Indexar y consultar el contenido utilizando una base de datos vectorial con persistencia local en disco.
4. Diseñar un prompt estricto con mitigación de alucinaciones, obligando al modelo a responder exclusivamente a partir del contexto recuperado o a abstenerse si la información no está en el libro.
5. Desarrollar una interfaz conversacional limpia que muestre las respuestas generadas y los fragmentos exactos del libro (con página) utilizados para construir la respuesta.

---

### 3. Stack Tecnológico Unificado (Fase 1 y Fase 2)

El stack fue seleccionado bajo el criterio de **arquitectura evolutiva**: no requiere reescritura de código entre el MVP y la fase avanzada, solo activación de capacidades modulares.

| Capa | Tecnología | Justificación Técnica |
| :--- | :--- | :--- |
| **Lenguaje** | **Python 3.13+** | Ecosistema maduro y estándar en aplicaciones de IA e indexación. |
| **Framework RAG** | **LlamaIndex** | Diseñado expresamente para RAG documental; maneja nodos, metadatos, citas de fuentes y sintetizadores de contexto de forma nativa y superior a otros frameworks. |
| **Parser de PDF** | **PyMuPDF (`fitz`)** | Extracción ultrarrápida, precisa y con bajo consumo de memoria. Mantiene mapeada la relación texto-página de forma nativa. |
| **Vector Database** | **Qdrant** | **Clave evolutiva:** En la Fase 1 opera en modo embebido en disco (`path="./qdrant_data"`). En la Fase 2, se conecta a Docker/Cloud sin cambiar la API. Soporta nativamente filtrado de metadatos y búsqueda híbrida. |
| **Embeddings** | **OpenAI `text-embedding-3-small`** *(Alt. Local: BGE-M3)* | Alto rendimiento multidimensional a coste casi nulo (indexar 200 páginas cuesta menos de $0.005 USD). Excelente captura semántica de conceptos técnicos. |
| **Generador (LLM)** | **OpenAI `gpt-4o-mini`** *(Alt. Local: Llama 3.1 8B vía Ollama)* | Excelente capacidad de seguimiento de instrucciones de restricción (baja alucinación), velocidad de inferencia alta y costos mínimos para desarrollo. |
| **Interfaz de Usuario** | **CLI (`devbook`) en Fase 1 · interfaz web por definir en Fase 2** | La Fase 1 se entrega como CLI reproducible. La tecnología de la interfaz web de Fase 2 está por decidir; debe ofrecer *streaming* y una vista desplegable de las citas/fuentes. |

---

### 4. Alcance del Proyecto por Fases

```
           FASE 1: MVP (Mínimo Producto Viable)
           ┌───────────────────────────────────────────────┐
           │ • 1 Libro de Software Testing (~200 págs).    │
           │ • Qdrant en modo embebido (local).            │
           │ • Ingesta por script CLI.                     │
           │ • Búsqueda vectorial densa estándar (Top-k).   │
           │ • Chat por CLI con fuentes citadas.           │
           └───────────────────────┬───────────────────────┘
                                   │ Evolución de arquitectura
                                   ▼
           FASE 2: Expansión y Optimización
           ┌───────────────────────────────────────────────┐
           │ • Multi-libro (biblioteca completa de dev).   │
           │ • Búsqueda Híbrida (Dense + Sparse / BM25).   │
           │ • Reranking semántico (Cohere / BGE-Rerank).  │
           │ • Qdrant dockerizado con filtrado por libro.  │
           │ • Subida de archivos desde la interfaz web.   │
           └───────────────────────────────────────────────┘
```

#### 4.1. Fase 1: MVP (Enfoque Inmediato)
* **Entrada de datos:** Un archivo PDF local correspondiente a un libro de testing de software (aprox. 200 páginas).
* **Ingesta:** Script que extrae texto, descarta páginas no informativas (índice, portada), divide en fragmentos (*chunks*) e indexa en Qdrant local.
* **Recuperación:** Búsqueda por similitud semántica (Top-$k$ fragmentos más relevantes, $k=4$).
* **Generación:** Prompt estricto anti-alucinación con citas de número de página.
* **Interfaz:** CLI `devbook` (`devbook chat`) que muestra la respuesta formateada y las fuentes utilizadas con libro y página.

#### 4.2. Fase 2: Expansión y Producción Personal
* **Soporte Multi-libro:** Capacidad para indexar múltiples libros (ej. arquitectura de software, bases de datos, patrones de diseño).
* **Búsqueda Híbrida (Hybrid Search):** Combinación de similitud semántica con búsqueda de palabras clave exactas (BM25) para encontrar funciones, anotaciones y términos técnicos específicos (ej. `@Mock`, `assertThrows`).
* **Capa de Reranking:** Uso de un modelo Reranker para ordenar los mejores fragmentos antes de enviarlos al LLM, reduciendo el ruido de contexto.
* **Filtrado por Metadatos desde la UI:** Posibilidad de seleccionar mediante un selector en la interfaz web si la consulta se realiza sobre un libro en particular o sobre toda la biblioteca.
* **Infraestructura:** Despliegue de Qdrant mediante contenedor Docker local.
* **Interfaz web:** tecnología por definir sobre `ChatService.stream_answer`, con diálogo continuo y fuentes desplegables.

#### 4.3. Fuera de Alcance (Out of Scope)
* Parseo de diagramas complejos o imágenes dentro del PDF (se procesa únicamente texto y bloques de código legibles).
* Autenticación multiusuario o roles (es una herramienta de uso personal del desarrollador).
* Soporte para edición o modificación de los archivos PDF originales.

---

### 5. Requisitos del Sistema

#### 5.1. Requisitos Funcionales (RF)

* **RF01 - Extracción Estructurada:** El sistema debe extraer el texto del PDF preservando la asociación unívoca de cada párrafo con su número de página real.
* **RF02 - Limpieza de Metadatos Iniciales:** El proceso de ingesta debe permitir excluir rangos de páginas prescindibles (como índices analíticos, dedicatorias o prólogos) para evitar contaminar el índice vectorial.
* **RF03 - Chunking Semántico Técnico:** El sistema debe fragmentar el documento en bloques de tamaño configurable (500 a 700 tokens con 10% de solapamiento), respetando límites de párrafos o bloques de código.
* **RF04 - Persistencia de Vectores:** Los embeddings deben generarse una sola vez y persistir en el almacenamiento de Qdrant; el sistema no debe reindexar el libro al reiniciar la aplicación.
* **RF05 - Recuperación de Contexto (Retrieval):** El motor debe transformar la consulta del usuario a vector y retornar los $k$ fragmentos más cercanos semánticamente.
* **RF06 - Control Estricto de Alucinación:** El sistema debe restringir al LLM para que responda únicamente con base en el contexto provisto. Si la respuesta no figura en los fragmentos, el modelo debe contestar explícitamente: *"Esta información no se encuentra en el libro proporcionado"*.
* **RF07 - Trazabilidad y Citas Obligatorias:** Cada respuesta generada debe mostrar de forma visual qué páginas del libro se usaron como evidencia para la respuesta.
* **RF08 - Formateo Técnico:** La salida generada por el asistente debe soportar Markdown estructurado (negritas, listas, bloques de código con resaltado de sintaxis).
* **RF09 - Interfaz Conversacional Fluida:** El servicio debe entregar la respuesta token por token (*streaming*). En Fase 1 la CLI `devbook chat` resuelve una consulta por invocación y muestra la respuesta completa con sus fuentes; el diálogo continuo y el acordeón colapsable con el texto crudo de los fragmentos llegan con la interfaz web de la Fase 2, cuya tecnología está por definir.

#### 5.2. Requisitos No Funcionales (RNF)

* **RNF01 - Latencia de Respuesta:** El tiempo de recuperación de fragmentos (*Retrieval*) no debe superar los 500 ms en modo local. La respuesta total (incluyendo inferencia de LLM) no debe superar los 5 segundos para iniciar el streaming.
* **RNF02 - Eficiencia de Costos:** El costo de indexación del libro de 200 páginas no debe superar los $0.05 USD, y cada consulta no debe exceder los $0.002 USD en consumo de tokens.
* **RNF03 - Portabilidad:** El proyecto debe ser completamente reproducible en un entorno virtual estándar de Python mediante un archivo `requirements.txt` o `pyproject.toml`.
* **RNF04 - Determinismo:** El parámetro de temperatura del modelo generador debe configurarse bajo ($\le 0.1$) para garantizar consistencia y evitar variaciones creativas del modelo.

---

### 6. Criterios de Aceptación del MVP

El MVP se considerará completado y exitoso si cumple con las siguientes validaciones:

1. **Prueba de Ingesta:** El PDF de ~200 páginas de testing es procesado e indexado en Qdrant sin errores de memoria ni pérdida de páginas.
2. **Prueba de Consulta Precisa:** Al preguntar: *"¿Qué es Boundary Value Analysis y cuál es su objetivo?"*, el sistema responde la definición sintetizada y referencia las páginas exactas del libro donde se explica dicho concepto.
3. **Prueba Anti-Alucinación:** Al preguntar sobre un tema ausente en el libro (ej. *"¿Cómo implementar una arquitectura de microservicios con Kafka?"*), el modelo declara explícitamente no tener información en el libro y **no intenta inventar** una respuesta técnica.
4. **Prueba de Interfaz:** La consulta ocurre a través de la CLI `devbook chat`, mostrando la respuesta formateada en Markdown y las fuentes utilizadas con libro y página. La interfaz web de la Fase 2 (por definir) y el desplegable con el fragmento del PDF se validan en esa fase.
