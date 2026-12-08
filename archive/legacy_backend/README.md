# Archived backend prototype

Historical reference only; not part of the supported application or startup path.
The active backend is `backend/app/`, launched from `backend` with
`python -m uvicorn app.main:app`.

These files previously lived at `backend/main.py`, `backend/ingestion.py`, and
`backend/retrieval.py`. No active application module imports them. They use
LangChain, OpenAI and Supabase, unlike the active MiniLM/FAISS/Hugging Face stack.
The PDF helper was copied from `backend/venv/utils/pdf_parser.py` so historical
source is preserved when the local virtual environment is no longer tracked.
The original local helper and environment are retained.

This archive is not maintained or verified runnable. Its dependencies, database
schema and configuration are not supported by the active requirements file.
It retains known historical API/import and upload-path issues. Do not deploy it,
import it into the active application, or add its dependencies to the active stack
without a separately scoped migration.
