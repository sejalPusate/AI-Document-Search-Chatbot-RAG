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

The default chunking loop does not terminate on ordinary nonempty input. Upload
and full RAG behavior are therefore not working end to end. Do not use actual
uploads for smoke checks until that bug is fixed. `/health`, empty/unsupported
upload validation and questions without an indexed document can be checked safely.

FAISS is in memory, global per process, and replaced on each successful upload.
Sources are raw text, without filenames or page citations. There is no auth,
conversation memory, OCR or persistent storage. Hugging Face generation requires
live integration validation; provider errors currently appear as answer strings.
The root README records additional limitations and manual credential rotation.
