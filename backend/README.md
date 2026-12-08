# Knowvia AI backend

The supported FastAPI source is `app/`. The older root-level backend scripts have
been archived under `../archive/legacy_backend/` and are not used by this app.

## Setup and run

See the [root README](../README.md) for full setup, product scope, security notes
and known blockers. From the repository root in Windows PowerShell:

```powershell
# Skip creation if the local environment already exists and works.
python -m venv backend/venv
.\backend\venv\Scripts\python.exe -m pip install -r backend/requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Edit the root .env privately and set HF_TOKEN.
cd backend
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Use `app.main:app`, not `main:app`. The local environment is ignored by Git and
remains on disk. Python 3.11 is the existing environment baseline.

## API contracts

| Method | Route | Request | Response |
| --- | --- | --- | --- |
| GET | `/health` | None | `{"status":"ok"}` |
| POST | `/upload` | Multipart field `file`, PDF or TXT | `{"message":"Document indexed successfully"}` when indexing succeeds |
| POST | `/ask` | `{"question":"Your question?"}` | `{"answer":"...","sources":["passage", "..."]}` |

Interactive API docs: http://127.0.0.1:8000/docs.
CORS allows localhost and 127.0.0.1 on port 3000. No frontend exists yet.

## Current limitations

The chunking termination defect is fixed. Document preparation is tested with
synthetic PDFs/TXT and a deterministic tokenizer double. Upload integration uses
real FastAPI and FAISS with fake embeddings and generation. Full RAG with the
actual embedding model and hosted LLM has not been validated by these tests.

FAISS is in memory, global per process, and replaced on each successful upload.
Sources are raw text, without filenames or page citations. There is no auth,
conversation memory, OCR or persistent storage. Hugging Face generation requires
live integration validation; provider errors currently appear as answer strings.
The root README records additional limitations and manual credential rotation.

## Document preparation

`extract_text()` returns typed `DocumentPage` records instead of one flat string.
PDF pages retain their original 1-based numbers, including blank pages; blank pages
emit no chunks. A wholly blank/image-only PDF is rejected with an OCR-not-supported
message. Password-protected or repaired/corrupted PDFs are rejected. TXT accepts
UTF-8 with an optional BOM; invalid UTF-8 and binary NUL data are rejected. Original
filenames, not temporary filenames, determine the supported type. MIME hints do
not override the filename extension.

`chunk_document()` processes pages independently and assigns document-wide,
zero-based chunk indexes. `DocumentChunk` contains `content`, `filename`, nullable
`page_number`, `chunk_index`, and `token_count`. The latter counts the decoded
content re-encoded with special tokens, exactly as checked before embedding.

Defaults: `CHUNK_SIZE=200`, `CHUNK_OVERLAP=50`. Both can be overridden in root
`.env` or the environment. Update any old local 500/100 overrides yourself; local
secret files are not modified by this change. Size must be positive, and overlap
must be in `[0, size)`. Explicit zero overlap is supported. Chunk size counts
content tokens, excluding special tokens. Size plus special tokens must fit the
smaller of `model.max_seq_length` and `tokenizer.model_max_length`; oversized
settings are rejected, not silently truncated. Decoded chunks are re-tokenized and
windows shortened if necessary, with a progress check after overlap adjustment.
The tokenizer and effective limit are obtained from the existing MiniLM model.

Metadata remains attached through FAISS search. The existing `/ask` response stays
`{answer, sources: [text, ...]}`; exposing structured citations is a later increment.

## Automated verification

From the repository root in PowerShell:

```powershell
.\backend\venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
cd backend
.\venv\Scripts\python.exe -m pytest -q
```

Ordinary tests use synthetic data and no model downloads or provider calls. The
real-model integration test skips unless you explicitly supply an existing local
all-MiniLM-L6-v2 snapshot. To run it from `backend` (substitute your actual path):

```powershell
$env:KNOWVIA_TEST_MODEL_DIR = 'C:\path\to\all-MiniLM-L6-v2-snapshot'
.\venv\Scripts\python.exe -m pytest -q -m integration
Remove-Item Env:KNOWVIA_TEST_MODEL_DIR
```

That optional test uses real tokenization and embeddings in local-files-only mode;
it does not exercise the hosted LLM. Unit tests simulate token expansion during
decode/re-encode and verify the effective limit, special-token budget and progress.

For a manual upload, start the backend as above, then from a second repository-root
PowerShell terminal create a synthetic TXT file and upload it:

```powershell
New-Item -ItemType Directory -Force backend/tmp | Out-Null
Set-Content -Encoding utf8 backend/tmp/preparation-smoke.txt 'Knowvia stores enterprise knowledge.'
curl.exe -f -F "file=@backend/tmp/preparation-smoke.txt" http://127.0.0.1:8000/upload
```

This exercises real model loading/embedding (and may download model files on first
use); it does not call the hosted answer model. Use only synthetic data for setup
verification. Metadata preservation is asserted by `tests/test_upload.py`; the
upload response intentionally remains a success message.
