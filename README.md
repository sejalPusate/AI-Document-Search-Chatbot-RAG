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
  Transformers (`all-MiniLM-L6-v2`), NumPy, Psycopg 3, PostgreSQL with pgvector, and a configurable Requests-based
  OpenRouter chat-completion client (live inference disabled by default).
- Intended flow: PDF/TXT extraction -> overlapping token chunks -> local embeddings
  -> exact pgvector cosine search -> retrieved context -> hosted LLM.
- Next.js connects to FastAPI through same-origin /api routes. Sign in, open
  Knowledge Base and upload one PDF or UTF-8 TXT file at a time (up to 5 MiB).
  Use Ask on a file to search that document or select All documents in chat.
  Completed conversations and their citation snapshots persist per account.
  Reopen, rename or delete them from Recent chats. Deleting a document leaves
  previous chat snapshots intact. Delete the chat to remove those copies.
- FastAPI requires a session for uploads, document management and questions.
  Search and duplicate detection are scoped to the authenticated user.
  Answers include structured citations and source passages.
- Retrieved passages and questions are sent to the external inference service.
  This is not a fully local or enterprise-ready data boundary.

### Known blockers and limitations

The original final-chunk infinite loop is fixed. PDF pages are prepared
independently, with original filenames and 1-based page numbers. TXT uses null
page numbers. Chunk defaults are 200 content tokens and 50 overlap tokens, with
special tokens included in each stored token_count. Oversized configurations are
rejected against the embedding model's effective sequence limit. Empty, corrupted,
unsupported and textless/scanned documents produce clear errors; no OCR is added.
Metadata is stored with pgvector embeddings; `/ask` still returns text
sources for API compatibility. Offline tests cover preparation and API integration
with fake tokenizer/embeddings/LLM. Opt-in MiniLM/pgvector tests verify
retrieval on five synthetic policy sections; the December 12 hosted check predates the storage migration.

Hugging Face live inference was blocked by billing. Generation now uses
`liquid/lfm-3-1.7b:free` through OpenRouter, with paid models rejected,
zero-price routing limits and provider fallbacks disabled. Live generated answers were checked against the four synthetic policy cases;
this does not establish general factuality or prompt-injection resistance. Generation failures return sanitized non-200 responses.
Each upload commits atomically and preserves existing documents on failure.
Readers use coherent snapshots. There is no OCR or broad
retrieval-quality evaluation beyond the small synthetic fixture. `/health` checks API liveness,
not model or provider readiness. See `backend/README.md` for Pytest commands.

A realistic credential was removed from the example configuration. If valid,
revoke it in the provider account and create a replacement. Historical Git objects
may still contain it; this cleanup does not rewrite history.

## Repository layout

```text
backend/
  app/
    main.py            FastAPI entrypoint and CSRF checks
    config.py          Environment-backed settings
    api/routes.py      Upload and question orchestration
    models/schemas.py  Request and response contracts
    models/documents.py Typed pages and chunks
    core/              Parsing, chunking, embeddings, pgvector, LLM client
  migrations/          Versioned PostgreSQL SQL scripts
  requirements.txt     Active runtime dependencies
  requirements-dev.txt Test dependencies
  tests/               Synthetic preparation and mocked pipeline tests
  README.md            Backend startup and API reference
frontend/               Next.js authentication, document management and chat
archive/legacy_backend/ Historical OpenAI/Supabase prototype; unsupported
.env.example            Safe configuration template
AGENTS.md               Engineering and security rules
```

Local environments, uploads and caches are ignored and may exist on disk. The
archived code is not an alternative supported entrypoint. Do not run `main:app`
from the backend directory.

## PostgreSQL setup

Follow [the database setup and verification guide](backend/README.md#step-5-postgresql-and-pgvector)
before uploading. Set the private root `.env` Session pooler `DATABASE_URL` and
install the database CA locally. Apply 001, 002, 003 and 004 once each in order. Stop older API instances before upgrading.
The backend stores document text, metadata and vectors in the private `knowvia`
schema. Each document is retained until explicitly deleted. Previous in-memory data requires
re-upload. Pre-authentication documents stay unassigned and hidden.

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
works. Configure the signing key in the [authentication guide](backend/README.md#authentication).
Start the frontend from the repository root in another terminal.

    cd frontend
    npm ci
    npm run dev

Open http://localhost:3000/signup. Use this exact hostname for local cookies
and the configured request origin. Production requires HTTPS.
Real generation requires LLM_ENABLED=true and a valid OPENROUTER_API_KEY in
the private root .env. Only enable this for material approved for external
processing. Questions, retrieved passages and metadata leave the backend.
Uploads and document management work with generation disabled.

See [backend instructions](backend/README.md) for API contracts and
[engineering rules](AGENTS.md) before changing the implementation.
