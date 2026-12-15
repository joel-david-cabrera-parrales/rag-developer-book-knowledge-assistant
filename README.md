# Developer Book Knowledge Assistant

Sistema RAG (*Retrieval-Augmented Generation*) de asistencia técnica sobre **literatura especializada para desarrolladores**.

Responde preguntas usando exclusivamente el contenido de libros técnicos en PDF, y cita la **página exacta** de donde sale cada afirmación. Si la respuesta no está en el libro, el asistente lo dice en lugar de inventarla.

- **Nada de alucinaciones**: respuesta restringida al contexto recuperado.
- **Trazable**: cada afirmación se acompaña de libro y número de página.
- **Local y reproducible**: vectores persistidos en disco, sin reindexar al reiniciar.
- **Multi-proveedor**: soporta OpenAI y Ollama (local) mediante variable de entorno.

> Especificación completa del proyecto en [`docs/proyecto-constitucion.md`](docs/proyecto-constitucion.md).

---

## Estado del proyecto

| Fase | Alcance | Estado |
| :--- | :--- | :--- |
| **Scaffold** | Estructura, dependencias, configuración `.env`, entrypoint | ✅ Completado |
| **Fase 1 (MVP)** | Ingesta CLI · recuperación densa · prompt anti-alucinación · chat CLI | ✅ Completado |
| **Fase 2** | UI Chainlit · multi-libro · búsqueda híbrida · reranking · Qdrant en Docker | 🚧 En curso (UI Chainlit) |

---

## Estado del MVP

El MVP está completo: el sistema indexa libros en PDF, responde preguntas con trazabilidad a páginas y se abstiene cuando la información no está en el libro.

---

## Stack

| Capa | Tecnología |
| :--- | :--- |
| Lenguaje | Python 3.13+ |
| Framework RAG | LlamaIndex |
| Parser de PDF | PyMuPDF (`fitz`) |
| Base vectorial | Qdrant (modo embebido en Fase 1) |
| Embeddings | OpenAI `text-embedding-3-small` / Ollama `nomic-embed-text` |
| Generador | OpenAI `gpt-4o-mini` / Ollama `llama3.1:8b` |
| Interfaz | CLI (`devbook`) · Chainlit (Fase 2) |
| Configuración | `pydantic-settings` + `.env` |

---

## Requisitos

- **Python 3.13 o superior** (`python --version`). Verificado en 3.15.
- **Git**
- **Cuenta de OpenAI** con API key (si usas `LLM_PROVIDER=openai`). La indexación de un libro de ~200 páginas cuesta menos de $0.01 USD.
- **Ollama instalado y ejecutando** (si usas `LLM_PROVIDER=ollama`). Descarga desde https://ollama.com.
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

Edita `.env` y completa como mínimo:

**Para OpenAI (proveedor por defecto):**

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

**Para Ollama (local, sin API key):**

```dotenv
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_CHAT_MODEL=llama3.1:8b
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
devbook --version
```

o, si el entorno no está activado:

```powershell
python -m devbook_rag --version
```

Salida esperada:

```
devbook 0.1.0
```

---

## Comandos CLI

| Comando | Descripción |
| :--- | :--- |
| `devbook --version` | Muestra la versión instalada |
| `devbook ingest <pdf>` | Procesa e indexa un PDF en Qdrant |
| `devbook chat "<pregunta>"` | Consulta el libro indexado y responde con citas |
| `devbook reset [--force]` | Elimina el índice vectorial embebido de Qdrant |
| `chainlit run app/main.py --host 127.0.0.1 --port 8000` | Inicia la interfaz web local |
| `pytest` | Tests unitarios e integración |
| `ruff check .` | Linting |
| `ruff format .` | Formateo |
| `mypy` | Chequeo de tipos |

### Ejemplos de uso

**Indexar un libro:**

```powershell
devbook ingest data/raw/software-testing.pdf --book-id software-testing
```

Si no pasas `--book-id`, se usa el valor de `BOOK_ID` del `.env`.  
Si no pasas el PDF, se usa `BOOK_PDF_PATH` del `.env`.

**Consultar:**

```powershell
devbook chat "¿Qué es Boundary Value Analysis?" --top-k 4 --book-id software-testing
```

Salida ejemplo:

```
--- Respuesta ---
Boundary Value Analysis (BVA) es una técnica de diseño de pruebas...
--- Fuentes ---
[1] Software Testing — Página 42: Define Boundary Value Analysis como...
[2] Software Testing — Página 45: Explica los casos extremos...
```

## Interfaz web (Chainlit)

La interfaz web consume `ChatService.stream_answer` a través del contenedor de dependencias: la lógica de abstención y de citas vive en el servicio, no en la UI.

**Requisitos:** un libro ya indexado (`devbook ingest ...`) y el `.env` configurado con el proveedor de IA.

**Arranque local:**

```powershell
chainlit run app/main.py --host 127.0.0.1 --port 8000
```

Si el entorno no está activado: `.\.venv\Scripts\chainlit.exe run app/main.py --host 127.0.0.1 --port 8000`.

Qué hace:

- Responde en *streaming*, token a token.
- Al terminar, adjunta las fuentes como elementos que se abren al lado del mensaje, con libro, página y texto del fragmento.
- Cuando la información no está en el libro, muestra la abstención sin fuentes.

**Límites y seguridad:**

- **Solo uso local.** Arranca siempre en `127.0.0.1`; no expongas la app en red.
- **Sin subida de archivos.** `.chainlit/config.toml` está versionado con la subida espontánea desactivada y con orígenes limitados a `localhost`/`127.0.0.1`.
- **Chainlit está archivado** y no recibe mantenimiento ni actualizaciones de seguridad. La vulnerabilidad [CVE-2026-110699](https://cert.pl/en/posts/2026/11/CVE-2026-110699/) (omisión del bloqueo de subida de archivos) no tiene parche: según el aviso, desactivar la subida solo afecta al frontend y los endpoints del backend siguen activos. Por eso la medida efectiva es no exponer la app en red.
- **Qdrant embebido** bloquea `data/qdrant` mientras la UI está abierta: cierra la UI antes de usar la CLI (y viceversa).

`.chainlit/translations/` y `.files/` siguen siendo estado local y están ignorados por git.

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

### Proveedor de IA

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `openai` | `openai` o `ollama` |
| `OPENAI_API_KEY` | — | **Obligatoria si usas OpenAI.** Clave de API. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de embeddings de OpenAI. |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Modelo generador de OpenAI. |
| `OLLAMA_HOST` | `http://localhost:11434` | Host de Ollama (solo si `LLM_PROVIDER=ollama`). |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Modelo de embeddings de Ollama. |
| `OLLAMA_CHAT_MODEL` | `llama3.1:8b` | Modelo generador de Ollama. |
| `LLM_TEMPERATURE` | `0.0` | Baja por determinismo (RNF04). |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | Límite de tokens de salida. |

### Vector store (Qdrant)

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `QDRANT_PATH` | `data/qdrant` | Ruta de persistencia en modo embebido. |
| `QDRANT_COLLECTION` | `devbook_chunks` | Nombre de la colección. |

Qdrant siempre opera en modo embebido en disco durante la Fase 1.

### Ingesta de documentos

| Variable | Default | Descripción |
| :--- | :--- | :--- |
| `BOOK_ID` | — (sin valor por defecto) | Identificador del libro (usado en los IDs de fragmentos). |
| `BOOK_TITLE` | — (sin valor por defecto) | Título mostrado en las citas. |
| `BOOK_PDF_PATH` | — (sin valor por defecto) | Ruta al PDF a indexar. |
| `BOOK_EXCLUDE_PAGES` | `""` (vacío) | Páginas a descartar: `1-8,12,20-23`. |
| `CHUNK_SIZE_TOKENS` | `600` | Tamaño de fragmento en tokens. |
| `CHUNK_OVERLAP_RATIO` | `0.1` | Solapamiento entre fragmentos (10%). |

La columna *Default* refleja los valores por defecto del código (`Settings`). Los valores de ejemplo (`software-testing`, `1-8`) provienen de `.env.example`, no del código.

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
| `LOG_LEVEL` | `INFO` | Nivel de logging. Usa `DEBUG` para ver tracebacks completos en la CLI. |

---

## Estructura del proyecto

```
.
├── app/                    # Interfaz web con Chainlit
│   ├── main.py             # Handlers de Chainlit (on_chat_start, on_message)
│   └── ui/                 # Componentes: fuentes y streaming
├── data/
│   ├── raw/                # PDFs originales (ignorados por git)
│   └── qdrant/             # Índice vectorial embebido (ignorados por git)
├── docs/
│   └── proyecto-constitucion.md
├── src/
│   └── devbook_rag/
│       ├── __main__.py     # Entrypoint CLI
│       ├── adapters/       # Adaptadores de infraestructura (PyMuPDF, Qdrant, OpenAI, Ollama)
│       ├── config/         # Configuración (Settings)
│       ├── container.py    # Inyección de dependencias
│       ├── domain/         # Entidades y puertos (sin dependencias externas)
│       ├── services/       # Casos de uso (ingesta, recuperación, chat)
│       └── ...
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

**`openai.OpenAIError: Missing credentials`**  
Falta la clave de API. Completa `OPENAI_API_KEY` en `.env` si usas `LLM_PROVIDER=openai`, o cambia a `LLM_PROVIDER=ollama` si quieres usar un modelo local sin clave.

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
La primera ejecución genera embeddings de todo el libro (llamadas a la API de OpenAI o a Ollama local). Las siguientes arrancan desde el índice ya persistido: no se reindexa.

---

## Documentación

- [`docs/proyecto-constitucion.md`](docs/proyecto-constitucion.md) — especificación técnica, alcance, requisitos funcionales y criterios de aceptación.

## Licencia

MIT.