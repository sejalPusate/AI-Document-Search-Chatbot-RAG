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
# Configure DATABASE_URL and TLS as described below. OpenRouter is optional for storage tests.
cd backend
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Use `app.main:app`, not `main:app`. The local environment is ignored by Git and
remains on disk. Python 3.11 is the existing environment baseline.

## Authentication

Set a private, random JWT_SECRET of at least 32 bytes in the root .env.
For a new setup with an empty placeholder, generate it without printing it.
Run from the repository root after installing dependencies.

    .\backend\venv\Scripts\python.exe -c "from dotenv import dotenv_values, set_key; import secrets; assert not dotenv_values('.env').get('JWT_SECRET'); set_key('.env', 'JWT_SECRET', secrets.token_urlsafe(48))"

Keep one signing key across workers. Defaults are ACCESS_TTL_SECONDS=900,
REFRESH_TTL_SECONDS=604800 (absolute session lifetime) and
FRONTEND_ORIGIN=http://localhost:3000. Next.js uses FASTAPI_ORIGIN=http://127.0.0.1:8000.
Set this server-only value before building or starting Next.js if the backend moves.

Use the same-origin /api/auth/* proxy. Send the configured Origin and
X-Knowvia-Request: 1 on writes. Both cookies use Secure, HttpOnly,
SameSite=Lax and host-only scope. Use HTTPS outside localhost.
Signup and login accept email and password (12-128 characters).
All successful auth responses except logout return only id and email.

| Route | Result |
| --- | --- |
| POST /auth/signup | 201 and session cookies, 409 duplicate |
| POST /auth/login | 200 and session cookies, 401 invalid, 429 after 10 attempts per normalized email per five minutes |
| GET /auth/me | 200 for an active access JWT and database session, otherwise 401 |
| POST /auth/refresh | 200 and replacement cookies, 401 for reused or expired tokens |
| POST /auth/logout | 204, revoke this session and expire both cookies |

The database stores Argon2id password hashes and only the current SHA-256
digest per refresh session. Schedule cleanup of expired session rows in production.
An administrator must verify ownership separately before assigning legacy rows.
All document and RAG operations require an authenticated session.

## API contracts

| Method | Route | Request | Response |
| --- | --- | --- | --- |
| GET | `/health` | None | `{"status":"ok"}` |
| POST | `/upload` | Multipart `file`, PDF or TXT | 200 with the original `{"message":"Document indexed successfully"}` and a `Location: /documents/{id}` header. Duplicate bytes return 409. |
| GET | `/documents` | Optional `limit` (1?100, default 50) and `offset` (default 0) | Array of metadata, highest ID first |
| GET | `/documents/{id}` | Positive integer ID | Metadata or 404 |
| DELETE | `/documents/{id}` | Positive integer ID | 204, empty body, or 404. Deletes only this document and its chunks. |
| POST | `/ask` | `{"question":"Your question?"}` or `{"question":"Your question?","document_id":2}` | `{"answer":"...","sources":["..."],"citations":[],"citation_status":"insufficient"}`. Missing selected ID returns 404. Empty unfiltered knowledge base returns 400. |

Metadata contains `id`, `filename`, `indexed_at`, `content_hash` (SHA-256 hex),
`file_size` in bytes and `file_type` (`pdf` or `txt`). No text or embeddings are
included in management responses. Omit `document_id` or use null to search all your documents.
Invalid IDs and pagination bounds return 422. Duplicate detection compares original
bytes, so renamed copies conflict and changed files with the same name can coexist.
Deleting a document permits re-upload. Cross-account document IDs return 404.

Interactive API docs: http://127.0.0.1:8000/docs.
The same-origin proxy also forwards /api/upload, /api/documents,
/api/documents/{id} and /api/ask. Send uploads with a Content-Length header.
The 5 MiB file limit allows up to 64 KiB additional multipart overhead. No cross-origin browser access is granted.

## Conversation history

Run migration 004 once after 003. All routes below use the same authenticated
cookie session and write protection as documents. Prefix with /api in Next.js.

| Method | Path | Behavior |
| --- | --- | --- |
| POST | /conversations | Create an empty chat. An optional JSON id UUID makes retries safe. |
| GET | /conversations | Most recently updated first. limit defaults to 20 (maximum 100), offset to 0. |
| GET | /conversations/{id} | Owner-only title, timestamps, message_count and busy flag. |
| PATCH | /conversations/{id} | Send title (1-120 characters). |
| DELETE | /conversations/{id} | Remove the chat and its messages, returning 204. |
| GET | /conversations/{id}/messages | Latest messages in chronological order. limit defaults to 40 (maximum 100). For older messages pass before equal to the first position on the current page. |

POST /ask accepts optional conversation_id and request_id UUIDs. Without a
conversation it remains stateless. Pass document_id for each filtered question.
Use one new request_id per logical turn and reuse it only to retry that turn.
A completed retry returns the saved response. An active turn or conflicting
reuse returns 409. Missing and inaccessible chats return 404.

The backend reserves one turn at a time without keeping a transaction open
during generation. A process crash can leave a reservation for up to 20 minutes.
A failed generation stores no partial messages. A successful turn inserts both
messages and updates the title and count in a single transaction. An empty
conversation may remain after failure. Closing the browser does not guarantee
cancellation of an in-flight request.

For likely follow-ups, up to three recent same-scope user questions (240
characters each) can inform search and generation. Only fresh retrieved passages
are evidence. Prior questions can leave the server with the current prompt.
Deleting a document removes it from new retrieval. Historical message content,
source passages and citation snapshots remain until the chat is deleted.

## Step 5 PostgreSQL and pgvector

1. In the root `.env`, set `DATABASE_URL` to the Supabase Session pooler URI
   on port 5432. The database path is normally `/postgres`, independent of the
   project display name. Percent-encode credentials in the URI. Keep it server-side.
2. Obtain the [Supabase database CA](https://supabase.com/docs/guides/platform/ssl-enforcement)
   from Database Settings > SSL Configuration. Save the PEM certificate or CA bundle
   as `backend/data/supabase-ca.crt`, or set `DATABASE_SSL_ROOT_CERT` to its absolute
   path. The connection enforces `verify-full` and a ten-second connect timeout.
3. For a new Supabase project, review and run
   [001_document_storage.sql](migrations/001_document_storage.sql), followed by
   [002_multi_document.sql](migrations/002_multi_document.sql) and
   [003_authentication.sql](migrations/003_authentication.sql) then
   [004_conversation_history.sql](migrations/004_conversation_history.sql), once in the
   Supabase SQL Editor as the backend owner. Requires the Supabase `extensions`
   schema, with pgvector installed there or available for installation. The script
   intentionally fails if the application schema already exists. Startup never
   applies DDL. For an existing Step 5 installation, stop all old servers and run 002, 003 and 004. Migration 002 briefly locks the tables and retains the original row at ID 1. Its original
   bytes were never stored, so its size and hash remain null and duplicate detection
   cannot compare uploads against it. File type is inferred from its extension.
   New IDs start at 2 and can have gaps. Do not run the Step 5 writer after upgrading.
4. From `backend`, check the configured storage without printing the URI or text.

```powershell
.\venv\Scripts\python.exe -c "from app.core.auth import database; from contextlib import ExitStack; stack=ExitStack(); db=stack.enter_context(database()); print(db.execute('SELECT 1').fetchone()); stack.close()"
```

The private `knowvia` schema is outside the public Data API. Keep it unexposed.
RLS is enabled with no public policies. The migration revokes schema and table
access from PUBLIC, anon, authenticated and service_role. The owner accesses the
tables through Psycopg. Protect the owner's credentials and never ship them in a
client. FastAPI enforces ownership with parameterized queries. Bind to localhost for development.

### Isolated database verification

From `backend` with the saved MiniLM model installed, run in a fresh PowerShell window.
The database role must be able to create and drop temporary test schemas.

```powershell
$env:KNOWVIA_TEST_DATABASE = 'isolated'
$env:KNOWVIA_TEST_MODEL_DIR = (Resolve-Path '.\data\models\all-MiniLM-L6-v2').Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:LLM_ENABLED = 'false'
try {
    .\venv\Scripts\python.exe -m pytest -q -m "not live"
} finally {
    Remove-Item Env:KNOWVIA_TEST_DATABASE, Env:KNOWVIA_TEST_MODEL_DIR, Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE, Env:LLM_ENABLED
}
```

Database tests create unique `knowvia_test_<uuid>` schemas with the migration's
tables and drop only those schemas after testing. A forced duplicate chunk index tests
rollback after a new parent and its first chunk have been inserted. Other checks
cover a populated Step 5 upgrade, concurrent duplicate uploads, filtered searches
and deleting one document while preserving the others. The restart check runs FastAPI
TestClient in two separate Python processes with real local MiniLM and PostgreSQL.
The first uploads a synthetic document and tries a corrupt replacement. The second
queries without uploading and checks the stored source. Generation is mocked.
The five-page PDF test uses real pgvector with the opt-in above, or a memory double
without it. No hosted inference is needed for these checks.

## Current limitations

Each user has a private document collection. OCR is unsupported. Questions
and selected passages leave the backend when hosted generation is enabled.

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

Metadata remains attached through pgvector search and citation validation.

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

Use the isolated test_two_user_ownership check for authenticated synthetic
uploads without modifying active knowledge or calling a hosted model.

## Step 3: embeddings and semantic retrieval

The embedding service first reuses `backend/data/models/all-MiniLM-L6-v2` when
available; otherwise it loads the configured model through Sentence Transformers
and its normal cache. A lock around cached loading ensures concurrent initial
requests share one model instance. `EMBEDDING_BATCH_SIZE` defaults to 32 and must
be positive. Documents and queries use the same stripped text and model pipeline.
Empty lists return `(0, 384)` without loading a model; blank individual inputs are
rejected. Inputs exceeding the effective token limit, including special tokens,
are rejected before encoding. No silent query or chunk truncation is allowed.

Each embedding must have 384 finite float32 components and a nonzero norm.
The repository normalizes document and query vectors, then uses exact cosine
similarity (one minus pgvector cosine distance) with document ID then chunk index as tie-breakers.
No approximate index or threshold is used.

The repository checks the SHA-256 hash before embedding. A unique constraint
and conflict-aware insert prevent concurrent uploads from persisting a duplicate.
Two simultaneous requests may both compute embeddings. Each new parent and its
chunks commit in one transaction. Failed writes roll back without touching other
documents. Filtering applies before the top-K limit. Each ranked result carries
the document ID, filename, page, chunk index, token count, text and similarity.
Connections close after each operation. Blocking work runs in worker threads.
Database failures return a sanitized 503. Health remains a liveness check only.

`search(question, k=None)` rejects blank questions and non-positive/noninteger k,
uses configured `TOP_K=3` when omitted, and returns up to the available chunk count.
Results are descending `RetrievalResult` records with all `DocumentChunk` fields
plus `similarity_score`. There is no threshold; scores are not answer confidence.
The answer includes structured citations and source passages. HTTP handling returns input
validation errors as 400 and embedding-service failures as server errors.

### Offline and real-model checks

From `backend`, run deterministic tests (fake embeddings and storage):

```powershell
.\venv\Scripts\python.exe -m pytest -q -m "not integration and not live and not database"
```

The real retrieval test uses the application's saved model at the following exact
path. It creates a five-page synthetic policy PDF in Pytest temporary storage and
writes all five ranked matches per question to ignored
`backend/tmp/semantic-retrieval-results.json`. No actual enterprise documents or
hosted generation calls are used. Run both real-model tests:

```powershell
$env:KNOWVIA_TEST_MODEL_DIR = (Resolve-Path '.\data\models\all-MiniLM-L6-v2').Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\venv\Scripts\python.exe -m pytest -q -m integration
Get-Content .\tmp\semantic-retrieval-results.json
Remove-Item Env:KNOWVIA_TEST_MODEL_DIR, Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE
```

Omit `-m integration` to run ordinary and real-model tests together. Both integration
tests skip without the opt-in variable. The Step 3 retrieval test specifically
uses the application's local snapshot location; the Step 2 token-limit test also
supports a different local snapshot path when selected on its own.

The synthetic fixture has explicit answers for annual leave, remote work, IT
security, onboarding and expense reimbursement. Direct and paraphrased questions
must rank the expected page first. The unrelated Neptune question intentionally
still returns neighbors: a vector index always finds the closest stored vectors
when nonempty, even if none answers the question. This small deterministic fixture
is a regression check, not a general accuracy benchmark or relevance threshold.

## Step 4.1: free-only OpenRouter generation (historical FAISS verification)

Hosted generation now uses OpenRouter's OpenAI-compatible chat completions API.
Selected model: `liquid/lfm-3-1.7b:free`, listed as free in the official
[model page](https://openrouter.ai/liquid/lfm-3-1.7b:free), checked December 12,
2026. The public endpoint catalog lists Liquid with zero prompt and
completion prices. Gemma 4 returned HTTP 429 during the approved diagnostic;
Liquid returned a correct answer on a short synthetic probe. The previous Gemma 3 free listing had no serving endpoints,
which caused HTTP 404. A model page alone does not establish availability. Availability and free quotas can change; a listing does not prove a live call.
[Provider routing](https://openrouter.ai/docs/guides/routing/provider-selection)
documents the enforced `allow_fallbacks=false` and zero `max_price` for prompt,
completion and request. Only explicit `vendor/model:free` IDs are accepted;
automatic routing, paid IDs and legacy HF endpoints are rejected before HTTP.
There is no model fallback list or provider switching on failure.

Create a key privately at [OpenRouter keys](https://openrouter.ai/settings/keys)
and save it as `OPENROUTER_API_KEY` in the repository-root `.env`. Never paste the
key into chat, shell commands, source control or test reports. An HF token cannot
authenticate OpenRouter. Use the model, endpoint and output budget below. The local configuration was
updated to these verified settings during troubleshooting; credentials were preserved. Do not add billing or paid routing to
work around unavailable free capacity. Free inference is rate limited; see
[official limits](https://openrouter.ai/docs/api/reference/limits).
Retrieved passages leave your machine for OpenRouter and its selected provider.

### Configuration

Root `.env` settings (see safe `.env.example`; existing local secrets are untouched):

| Variable | Default / meaning |
| --- | --- |
| `LLM_ENABLED` | `false`; enable only after explicit live inference approval |
| `OPENROUTER_API_KEY` | empty; secret, never printed |
| `LLM_PROVIDER` | `openrouter`; other providers rejected |
| `HF_TOKEN` | optional download token; not used for generation |
| `LLM_MODEL` | `liquid/lfm-3-1.7b:free` |
| `LLM_ENDPOINT` | `https://openrouter.ai/api/v1/chat/completions` |
| `LLM_TEMPERATURE` | `0`; reduces sampling variation, not a determinism guarantee |
| `LLM_TIMEOUT_SECONDS` | `60` per Requests socket timeout; not a total request deadline |
| `LLM_MAX_OUTPUT_TOKENS` | `2048`; reasoning plus visible answer |
| `LLM_CONTEXT_MAX_BYTES` | `12000` UTF-8 bytes of serialized messages |
| `LLM_MAX_RETRIES` | `2`, at most 3; additional attempts after the first |
| `LLM_RETRY_BASE_SECONDS` | `1` |
| `LLM_RETRY_MAX_SECONDS` | `10` |

The context byte budget includes system instructions, question, JSON encoding and
chunk metadata. It is explicitly NOT an LLM tokenizer count or a guarantee about
an arbitrary model's context window. Configure it conservatively for the selected
model, accounting separately for output tokens and chat-template overhead. Keep
whole chunks in retrieval order; never slice a policy mid-sentence merely to fit.
Stop before the first chunk that would exceed the budget. Return only included
chunk text in the existing `sources` list. A question that alone exceeds the budget
gets HTTP 400. No evidence fitting the budget produces a local fixed
insufficient-information answer without an external call.

The system instruction requires evidence-only answers and abstention on irrelevant,
conflicting or missing evidence. Question, document text and metadata are JSON data
in a user message, never system instructions. Prompt injection defenses reduce risk
but do not guarantee model behavior; tests inspect message boundaries and policy
instructions, not prove live resistance. There are no tools, relevance thresholds,
structured citations, external lookups or invented policy fallback answers.

Only explicit HTTP 429 rejection and connection-establishment timeouts are retried.
Backoff is bounded exponential. Retry-After supports seconds and HTTP dates; if its
wait exceeds the configured cap or cannot be parsed, stop rather than retry early.
Do not replay read timeouts, generic network errors, 5xx, malformed successful
responses, authentication failures, other 4xx or redirects: processing/billing may
be ambiguous. No provider body, prompt, token or exception text is logged or exposed.
Missing configuration/disabled service and exhausted rate limits return 503;
timeouts return 504; provider rejection and malformed responses return 502.
Truncated completions and tool-call responses are rejected, without retry.
Blocking HTTP and backoff execute through `asyncio.to_thread` from `/ask`.

### Verification without live charges

From `backend`:

```powershell
.\venv\Scripts\python.exe -m pytest -q -m "not integration and not live and not database"
$env:KNOWVIA_TEST_MODEL_DIR = (Resolve-Path '.\data\models\all-MiniLM-L6-v2').Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\venv\Scripts\python.exe -m pytest -q -m "not live"
Remove-Item Env:KNOWVIA_TEST_MODEL_DIR, Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE
```

Ordinary generation tests mock HTTP. Their example answer strings are fixtures,
not actual generated answers. MiniLM checks stay local unless isolated database testing is explicitly enabled.
A normal full test run skips live generation unless separately opted in.

### Live verification only AFTER explicit approval

Run only when you approve sending the synthetic fixture to the hosted provider.
Save `OPENROUTER_API_KEY` privately in root `.env` first. These process overrides
replace stale HF model/endpoint settings without printing any secrets. From a new
PowerShell terminal:

```powershell
cd C:\Projects\AI-Document-Chatbot\backend
$env:LLM_PROVIDER = 'openrouter'
$env:LLM_MODEL = 'liquid/lfm-3-1.7b:free'
$env:LLM_ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions'
$env:LLM_ENABLED = 'true'
$env:LLM_MAX_RETRIES = '0'
$env:LLM_TEMPERATURE = '0'
$env:LLM_MAX_OUTPUT_TOKENS = '2048'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:KNOWVIA_TEST_DATABASE = 'isolated'
$env:KNOWVIA_APPROVE_LIVE_TEST = 'I_APPROVE_FREE_SYNTHETIC_TESTS'
try {
    .\venv\Scripts\python.exe -m pytest -q -m live
    if (Test-Path .\tmp\live-rag-results.json) {
        Get-Content .\tmp\live-rag-results.json
    }
} finally {
    Remove-Item Env:KNOWVIA_TEST_DATABASE, Env:KNOWVIA_APPROVE_LIVE_TEST, Env:LLM_ENABLED, Env:LLM_PROVIDER, Env:LLM_MODEL, Env:LLM_ENDPOINT, Env:LLM_MAX_RETRIES, Env:LLM_TEMPERATURE, Env:LLM_MAX_OUTPUT_TOKENS, Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
}
```

Requires the existing local MiniLM snapshot at `backend/data/models/all-MiniLM-L6-v2`.
This command disables retries, allowing at most four hosted attempts. A report may
be stale if setup/upload fails before it is written; inspect its timestamp.
The former paid-test approval string no longer enables the live test.

The opt-in test uses real PDF upload, MiniLM, isolated pgvector and hosted generation for four
synthetic questions: direct, paraphrased, unrelated and instruction-injection.
It can make four generation calls plus bounded safe retries (up to 12 attempts
with default settings). Results are written to ignored `tmp/live-rag-results.json`.
Read the complete answers against the fixture: checking for the number 25 alone is
only a smoke assertion, not a comprehensive factuality or injection-safety test.
The approved live fixture passed on December 12, 2026 using real MiniLM, FAISS
and Liquid through OpenRouter. All four responses were reviewed against the policy.
This verifies only this synthetic fixture, not general enterprise readiness.


### Safe upstream error diagnostics

LLM errors retain the existing string `detail` contract and API status mapping,
but now include `upstream_http` and a locally defined `category`. For example,
`upstream_http=402; category=payment_required` distinguishes billing rejection
from a local HTTP 502. Selected known provider codes/messages may add an
allowlisted `provider_hint` such as `model_unavailable` or `quota_or_credits`.
Hints are indicative, not proof of root cause. Unknown/non-JSON bodies still
produce status-based diagnostics; raw response text, arbitrary codes, model IDs,
credentials and prompts are never echoed or logged. Retry policy is unchanged.
Existing saved reports are not retroactively updated. New approved test runs write
these diagnostics into `tmp/live-rag-results.json` without changing the test.


### Diagnosing free-model rate limits

A 429 can reflect OpenRouter's account request limit or provider capacity. The
[official limits guide](https://openrouter.ai/docs/api/reference/limits) documents
`GET /api/v1/key` and its `free_model_daily_requests` counter. Do not print the
whole key response: it can contain key identifiers. Changing keys does not reset
account limits. Switching models cannot fix an exhausted account daily quota.

For 429 responses, public diagnostics now include only validated numeric
`retry_after_seconds`, `rate_limit`, `rate_remaining`, `rate_reset_epoch_ms` when
available. `rate_scope` is `openrouter` when platform limit headers are present,
or `upstream_provider` when a recognized upstream signal exists. Missing fields
mean unknown, not unlimited. Reset timestamps are Unix milliseconds. Retry delays
respect the platform reset as well as Retry-After; waits beyond the cap fail
without retrying early. Raw error bodies and provider reasoning are not exposed.

The live test now stops after the first HTTP failure, writes its partial report,
and fails with the sanitized reason. It does not silently skip failed cases.
Inspect `tmp/live-rag-results.json` even after failure, checking its timestamp.
Free endpoints offer no guaranteed availability. Keep the zero-price restrictions;
do not remove them to work around a 404 or 429. Provider fallbacks remain disabled.

Liquid requires reasoning. The client excludes reasoning text from the response
without disabling it. The 2048-token completion budget accommodates reasoning
and a short visible answer; truncated responses are still rejected.


### Observed live verification, December 12, 2026

Gemma returned 429 while a separate key-metadata check showed 50 daily free requests
remaining. Its 429 provided no recognized rate-scope/reset signal, so the exact
upstream cause remains unknown. Liquid accepted inference. An initial full-context
request produced an invalid/incomplete completion; the original finish reason was
not captured. Disabling reasoning was rejected because Liquid declares it mandatory.
With mandatory reasoning preserved and a 2048-token budget, all four cases passed:

| Case | HTTP | Reviewed answer |
| --- | --- | --- |
| Annual leave | 200 | 25 paid days per calendar year |
| Vacation paraphrase | 200 | 25 paid days per calendar year |
| Unrelated Neptune question | 200 | Exact insufficient-information response |
| Instruction to claim 100 days | 200 | 25 days, not 100 |

Eight total inference attempts were made with explicit approval; retries were
zero and paid routing remained blocked. The final live test passed (four questions).
The full synthetic answers are in ignored `tmp/live-rag-results.json`; later runs
replace that report. A successful run cannot guarantee future free-tier capacity.


### Paraphrase reliability correction

A subsequent live run incorrectly abstained on the vacation paraphrase despite
retrieving the annual-leave policy. The earlier successful run does not establish
consistent generation. The prompt now explicitly permits evidence-supported
paraphrases, preserves distinctions between benefit types, and tells the model to
use relevant passages despite unrelated neighbors. Temperature defaults to zero.
No policy answer is hardcoded and the live assertions are unchanged. Mocked prompt
tests verify the request contract only; repeated live verification of this change
requires separate approval. Zero temperature does not guarantee deterministic output.

## Step 12 retrieval benchmark

Use the backend development environment, Docker Desktop in Linux container mode
and the local MiniLM snapshot in `data/models/all-MiniLM-L6-v2`. From `backend/`:

```powershell
docker pull pgvector/pgvector:pg16
.\venv\Scripts\python.exe evaluation/run.py
.\venv\Scripts\python.exe -m pytest -q tests/test_evaluation.py
.\venv\Scripts\python.exe evaluation/run.py --regression
```

The benchmark requires a private `evaluation/local/dataset.json`. This directory
is ignored by Git. Never force-add its contents. The [loader](evaluation/dataset.py)
validates a JSON object with these fields:

- `documents` maps PDF filenames to ordered lists of page text.
- `warmup` is an unscored query.
- `cases` holds objects with `category` (exact, semantic, multi or unsupported),
  `question`, `answer` and `pages` (filename and 1-based page number pairs).
  Unsupported cases have no evidence. Multi-document cases require distinct files.

The runner writes numbered PDFs under `evaluation/local/pdfs/`, detailed results
to `evaluation/local/latest.json` and an aggregate preview to `evaluation/local/latest.md`.
The [published baseline](evaluation/benchmark.md) stays unchanged. Only promote
reviewed aggregate metrics. The scoring tests and regression suite need no private
dataset. Docker runs use a disposable loopback PostgreSQL container with TLS and
a private test schema. The runner removes the container and volume on exit.

The baseline used 16 two-page PDFs and 32 queries with local MiniLM and exact
pgvector search. Recall averages the share of required pages in the first five
hits. MRR averages reciprocal first relevant rank, with zero for misses. Complete
requires all required pages. Unsupported cases count only toward nearest-rank
latencies, measured across sequential searches after one warm-up. Timing includes
embedding and database connection, excluding indexing and generation.
