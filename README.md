# Knowvia AI

Knowvia AI is an Enterprise Knowledge Assistant built around Retrieval-Augmented
Generation (RAG). The V1 product goal is to let users upload enterprise documents,
retrieve relevant information, and ask questions through a simple chatbot with
source citations.

## Current implementation status

This repository contains an early backend prototype, not a completed enterprise
product. Steps 2 and 3 add page-aware preparation and validated semantic retrieval.
Step 4.1 adds free-only OpenRouter generation; one synthetic live RAG run passed; a later run exposed inconsistent paraphrase answers.

- Active application: `backend/app/main.py` (`app.main:app`).
- Stack: Python, FastAPI, Uvicorn, Pydantic Settings, PyMuPDF, Sentence
  Transformers (`all-MiniLM-L6-v2`), NumPy, in-memory FAISS, and a configurable Requests-based
  OpenRouter chat-completion client (live inference disabled by default).
- Intended flow: PDF/TXT extraction -> overlapping token chunks -> local embeddings
  -> normalized FAISS inner-product search -> retrieved context -> hosted LLM.
- API routes exist for upload, questions and health. Sources currently contain raw
  passages, not document/page citations.
- No frontend, authentication, user isolation, persistent index, conversation
  history, or deployment pipeline is included.
- One global in-memory index is shared per process; a new upload replaces the
  previous document and a restart loses it. Multiple workers do not share state.
- Retrieved passages and questions are sent to the external inference service.
  This is not a fully local or enterprise-ready data boundary.

### Known blockers and limitations

The original final-chunk infinite loop is fixed. PDF pages are prepared
independently, with original filenames and 1-based page numbers. TXT uses null
page numbers. Chunk defaults are 200 content tokens and 50 overlap tokens, with
special tokens included in each stored token_count. Oversized configurations are
rejected against the embedding model's effective sequence limit. Empty, corrupted,
unsupported and textless/scanned documents produce clear errors; no OCR is added.
Metadata is retained in memory alongside FAISS vectors; `/ask` still returns text
sources for API compatibility. Offline tests cover preparation and API integration
with fake tokenizer/embeddings/LLM. Opt-in real MiniLM/FAISS tests also verify
retrieval on five synthetic policy sections; the four-question hosted RAG fixture also passed on December 12, 2026.

Hugging Face live inference was blocked by billing. Generation now uses
`liquid/lfm-3-1.7b:free` through OpenRouter, with paid models rejected,
zero-price routing limits and provider fallbacks disabled. Live generated answers were checked against the four synthetic policy cases;
this does not establish general factuality or prompt-injection resistance. Generation failures return sanitized non-200 responses.
Index replacement is now atomic and preserves the old document on failure;
readers use coherent snapshots. There is no upload-size limit, OCR or broad
retrieval-quality evaluation beyond the small synthetic fixture. `/health` checks API liveness,
not model or provider readiness. See `backend/README.md` for Pytest commands.

A realistic credential was removed from the example configuration. If valid,
revoke it in the provider account and create a replacement. Historical Git objects
may still contain it; this cleanup does not rewrite history.

## Repository layout

```text
backend/
  app/
    main.py            FastAPI entrypoint and CORS
    config.py          Environment-backed settings
    api/routes.py      Upload and question orchestration
    models/schemas.py  Request and response contracts
    models/documents.py Typed pages and chunks
    core/              Parsing, chunking, embeddings, FAISS, LLM client
  requirements.txt     Active runtime dependencies
  requirements-dev.txt Test dependencies
  tests/               Synthetic preparation and mocked pipeline tests
  README.md            Backend startup and API reference
archive/legacy_backend/ Historical OpenAI/Supabase prototype; unsupported
.env.example            Safe configuration template
AGENTS.md               Engineering and security rules
```

Local environments, uploads and caches are ignored and may exist on disk. The
archived code is not an alternative supported entrypoint. Do not run `main:app`
from the backend directory.

## Local setup (Windows PowerShell)

Run from the repository root. Python 3.11 is the existing environment baseline.
Skip environment creation if `backend/venv` already exists and works.

```powershell
python -m venv backend/venv
.\backend\venv\Scripts\python.exe -m pip install -r backend/requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit the root `.env` privately to set `OPENROUTER_API_KEY` to your OpenRouter key. Do not
paste credentials into source files or logs. The application resolves `.env` from
the repository root regardless of the launch directory. Optional settings are
listed in `.env.example`. Update old `LLM_MODEL` and `LLM_ENDPOINT` overrides to
the OpenRouter values there; enable `LLM_ENABLED` only after live-call approval. The embedding model may download on first use; answer
generation requires external service access and a compatible model/API.

Start the existing backend:

```powershell
cd backend
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Using the environment's interpreter directly avoids activation-policy issues.
The dependency file declares minimum versions; it is not a reproducible lockfile.

## Local setup (macOS/Linux)

From the repository root:

```sh
python3 -m venv backend/venv
backend/venv/bin/python -m pip install -r backend/requirements.txt
[ -f .env ] || cp .env.example .env
# Edit the root .env privately before requesting generated answers.
cd backend
./venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for API documentation. Check liveness from a second
PowerShell terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected result: `status` is `ok`. This does not establish that upload or generation
works. CORS currently permits `http://localhost:3000` and
`http://127.0.0.1:3000`; no frontend is supplied.

See [backend instructions](backend/README.md) for API contracts and
[engineering rules](AGENTS.md) before changing the implementation.
