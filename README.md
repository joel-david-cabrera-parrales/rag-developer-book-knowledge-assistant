# Developer Book Knowledge Assistant

Sistema RAG (*Retrieval-Augmented Generation*) de asistencia técnica sobre **literatura especializada para desarrolladores**.

Responde preguntas usando exclusivamente el contenido de libros técnicos en PDF, y cita la **página exacta** de donde sale cada afirmación. Si la respuesta no está en el libro, el asistente lo dice en lugar de inventarla.

- **Nada de alucinaciones**: respuesta restringida al contexto recuperado.
- **Trazable**: cada afirmación se acompaña de libro y número de página.
- **Local y reproducible**: vectores persistidos en disco, sin reindexar al reiniciar.

> Especificación completa del proyecto en [`docs/proyecto-constitucion.md`](docs/proyecto-constitucion.md).

---

## Estado del proyecto

| Fase | Alcance | Estado |
| :--- | :--- | :--- |
| **Scaffold** | Estructura, dependencias, configuración `.env`, entrypoint | ✅ Completado |
| **Fase 1 (MVP)** | Ingesta CLI · recuperación densa · prompt anti-alucinación · chat Chainlit | 🚧 En desarrollo |
| **Fase 2** | Multi-libro · búsqueda híbrida · reranking · Qdrant en Docker | ⏳ Pendiente |

Actualmente el repositorio contiene el esqueleto y las dependencias; la ingesta y la interfaz aún no están implementadas.

---

## Stack

| Capa | Tecnología |
| :--- | :--- |
| Lenguaje | Python 3.13+ |
| Framework RAG | LlamaIndex |
| Parser de PDF | PyMuPDF (`fitz`) |
| Base vectorial | Qdrant (modo embebido en Fase 1) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Generador | OpenAI `gpt-4o-mini` |
| Interfaz | Chainlit |
| Configuración | `pydantic-settings` + `.env` |

---

## Requisitos

- **Python 3.13 o superior** (`python --version`). Verificado en 3.15.
- **Git**
- **Cuenta de OpenAI** con API key (la indexación de un libro de ~200 páginas cuesta menos de $0.01 USD).
- ~1 GB de espacio libre (dependencias + índice vectorial).

---

## Puesta en marcha

### 1. Clonar el repositorio

```powershell
git clone <URL_DEL_REPOSITORIO>
cd rag-developer-book-knowledge-assistant
```

### 2. Crear y activar el entorno virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

> Si PowerShell bloquea el script de activación:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
> (afecta solo a esa sesión de terminal).
>
> Si no quieres activar nada, puedes usar `.\.venv\Scripts\python.exe` en lugar de `python` en cada comando.

### 3. Instalar dependencias

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

El flag `-e` instala el proyecto en modo editable: los cambios en `src/` se reflejan sin reinstalar.

Si solo necesitas ejecutar la app (sin tests ni linters), omite el extra `dev`:

```powershell
python -m pip install -e .
```

### 4. Configurar las variables de entorno

```powershell
Copy-Item .env.example .env      # macOS/Linux: cp .env.example .env
```

Edita `.env` y completa como mínimo la clave de OpenAI:

```dotenv
OPENAI_API_KEY=sk-...
```

El resto de valores funcionan con los defaults. Referencia completa en [Variables de entorno](#variables-de-entorno).

`.env` está en `.gitignore`: nunca se sube al repositorio.

### 5. Colocar el libro

Deja el PDF en `data/raw/` y ajusta la ruta en `.env`:

```dotenv
BOOK_PDF_PATH=data/raw/software-testing.pdf
```

`data/raw/` y `data/qdrant/` están ignorados por git (solo se versionan sus `.gitkeep`).

### 6. Verificar la instalación

```powershell
devbook
```

o, si el entorno no está activado:

```powershell
python -m devbook_rag
```

Salida esperada:

```
Developer Book Knowledge Assistant
v0.1.0 - estructura inicial lista. Ingesta y chat pendientes.
```

Si ves eso, el entorno está correcto.

---

## Comandos

| Comando | Descripción | Estado |
| :--- | :--- | :--- |
| `devbook` | Verifica que el paquete está instalado | ✅ Disponible |
| `python -m devbook_rag` | Igual que el anterior, sin entrypoint | ✅ Disponible |
| `python -m scripts.ingest` | Indexa el PDF en Qdrant | 🚧 Fase 1 |
| `chainlit run app/chat.py -w` | Levanta la interfaz de chat | 🚧 Fase 1 |
| `pytest` | Tests unitarios e integración | ✅ Configurado |
| `ruff check .` | Linting | ✅ Configurado |
| `ruff format .` | Formateo | ✅ Configurado |
| `mypy` | Chequeo de tipos | ✅ Configurado |

### Calidad de código

```powershell
python -m ruff check .        # lint
python -m ruff format .       # formato
python -m mypy                # tipos
python -m pytest              # tests (los de integración: -m integration)
```

---

## Variables de entorno

Definidas en `.env` (plantilla en `.env.example`).

### OpenAI

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` | — | **Obligatoria.** Clave de API. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de embeddings. |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Modelo generador. |
| `LLM_TEMPERATURE` | `0.0` | Baja por determinismo (RNF04). |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | Límite de tokens de salida. |

### Qdrant

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `QDRANT_MODE` | `embedded` | `embedded` (disco local) o `server` (Docker/Cloud). |
| `QDRANT_PATH` | `data/qdrant` | Ruta de persistencia en modo embebido. |
| `QDRANT_URL` | `http://localhost:6333` | URL del servidor (solo `server`). |
| `QDRANT_API_KEY` | — | API key si el servidor la requiere. |
| `QDRANT_COLLECTION` | `devbook_chunks` | Nombre de la colección. |

### Ingesta

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `BOOK_ID` | `software-testing` | Identificador del libro. |
| `BOOK_TITLE` | `Software Testing` | Título mostrado en las citas. |
| `BOOK_PDF_PATH` | `data/raw/software-testing.pdf` | Ruta al PDF. |
| `BOOK_EXCLUDE_PAGES` | `1-8` | Páginas a descartar: `1-8,12,20-23`. |
| `CHUNK_SIZE_TOKENS` | `600` | Tamaño de fragmento. |
| `CHUNK_OVERLAP_RATIO` | `0.1` | Solapamiento entre fragmentos (10%). |

### Recuperación y respuesta

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `RETRIEVAL_TOP_K` | `4` | Fragmentos recuperados por consulta. |
| `MIN_RELEVANCE_SCORE` | `0.35` | Por debajo de este score se abstiene sin llamar al LLM. |
| `ABSTENTION_MESSAGE` | *(ver `.env.example`)* | Mensaje cuando la respuesta no está en el libro. |

### Aplicación

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `APP_ENV` | `local` | Entorno de ejecución. |
| `LOG_LEVEL` | `INFO` | Nivel de logging. |

---

## Estructura del proyecto

```
.
├── app/                    # Interfaz Chainlit
│   └── ui/                 # Componentes: citas, formato
├── data/
│   ├── raw/                # PDFs originales (ignorados por git)
│   └── qdrant/             # Índice vectorial embebido (ignorado por git)
├── docs/
│   └── proyecto-constitucion.md
├── scripts/                # CLIs: ingesta, evaluación
├── src/
│   └── devbook_rag/
│       ├── __main__.py     # Entrypoint
│       ├── domain/         # Modelos y errores (sin dependencias externas)
│       ├── ingestion/      # PDF → limpieza → chunking → indexado
│       ├── retrieval/      # Búsqueda vectorial / híbrida / reranking
│       ├── generation/     # Prompt anti-alucinación y respuesta
│       └── vectorstore/    # Configuración de Qdrant
├── tests/
│   ├── unit/
│   └── integration/
├── pyproject.toml
└── .env.example
```

---

## Problemas comunes

**`ERROR: No matching distribution found for onnxruntime`**
PyMuPDF 2.x depende de `onnxruntime`, que aún no publica wheels para Python 3.15. El proyecto fija `pymupdf>=1.28.2,<2` justamente por esto. Si tocaste esa restricción, revíertela o usa Python 3.13/3.14.

**`No suitable Python runtime found` al usar `py -3.12`**
El launcher de Windows solo registra las instalaciones que se instalaron con él. Usa `python` (el del PATH) o la ruta absoluta a `python.exe`.

**PowerShell: `... no se puede cargar porque la ejecución de scripts está deshabilitada`**
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**`ImportError: cannot import name 'LogExporter' from 'opentelemetry.sdk._logs.export'`**
Conflicto entre `chainlit → literalai → traceloop-sdk` y `opentelemetry-sdk 1.46+`, que eliminó ese alias. El proyecto fija `opentelemetry-sdk>=1.38,<1.46` para evitarlo. Si actualizas dependencias a mano, mantén ese techo.

**`portalocker` / "resource temporarily unavailable" al indexar**
Qdrant en modo embebido **bloquea `data/qdrant` mientras un proceso lo tiene abierto**. Cierra la app de chat antes de lanzar la ingesta (y viceversa). En Fase 2, con Qdrant en Docker, esto desaparece.

**La ingesta tarda mucho**
La primera ejecución genera embeddings de todo el libro (llamadas a la API de OpenAI). Las siguientes arrancan desde el índice ya persistido: no se reindexa.

---

## Documentación

- [`docs/proyecto-constitucion.md`](docs/proyecto-constitucion.md) — especificación técnica, alcance, requisitos funcionales y criterios de aceptación.

## Licencia

MIT.
