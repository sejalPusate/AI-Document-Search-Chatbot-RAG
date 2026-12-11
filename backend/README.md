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
real FastAPI and FAISS with fake embeddings and generation. Actual MiniLM and FAISS retrieval have also been verified on synthetic policies.
Hosted generation remains unvalidated.

FAISS is in memory, global per process, and replaced on each successful upload.
Sources are raw text, without filenames or page citations. There is no auth,
conversation memory, OCR or persistent storage. Hugging Face generation requires
live integration validation; provider errors now return sanitized HTTP errors.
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

## Step 3: embeddings and semantic retrieval

The embedding service first reuses `backend/data/models/all-MiniLM-L6-v2` when
available; otherwise it loads the configured model through Sentence Transformers
and its normal cache. A lock around cached loading ensures concurrent initial
requests share one model instance. `EMBEDDING_BATCH_SIZE` defaults to 32 and must
be positive. Documents and queries use the same stripped text and model pipeline.
Empty lists return `(0, 384)` without loading a model; blank individual inputs are
rejected. Inputs exceeding the effective token limit, including special tokens,
are rejected before encoding. No silent query or chunk truncation is allowed.

Outputs must have exactly one 384-dimensional vector per input, finite float32
values and nonzero norms. Both indexing and search normalize vectors with the same
L2 procedure, so FAISS `IndexFlatIP` scores represent cosine similarity. Float64
norm computation avoids overflow before returning contiguous float32 vectors.

`VectorStore.replace_chunks()` replaces the single document. It constructs and
validates a new index and immutable metadata tuple before publishing them together
under a lock. Failure leaves the old snapshot usable. A search captures one
snapshot before embedding its query; concurrent replacement cannot change its
vector-to-metadata mapping. Concurrent writers use last-completed-publication wins.
This is in-process consistency, not persistent or multi-worker shared storage.

`search(question, k=None)` rejects blank questions and non-positive/noninteger k,
uses configured `TOP_K=3` when omitted, and returns up to the available chunk count.
Results are descending `RetrievalResult` records with all `DocumentChunk` fields
plus `similarity_score`. There is no threshold; scores are not answer confidence.
`/ask` still returns `{answer, sources: [text, ...]}`. HTTP handling returns input
validation errors as 400 and embedding-service failures as server errors.

### Offline and real-model checks

From `backend`, run deterministic tests (fake embeddings, real FAISS):

```powershell
.\venv\Scripts\python.exe -m pytest -q -m "not integration"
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

## Step 4: grounded generation (live verification pending)

Official documentation checked for this increment:
- [HF chat completions](https://huggingface.co/docs/inference-providers/tasks/chat-completion)
  documents the OpenAI-compatible `https://router.huggingface.co/v1` API.
- [Mistral 7B Instruct v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
  reports that no Inference Provider deploys this model. The old
  `api-inference.huggingface.co/models/...` client is replaced by the current chat
  contract; no successful call to the legacy endpoint is claimed.

Provider remains Hugging Face. Proposed alternative: select a currently served
chat model from [HF Inference Models](https://huggingface.co/inference/models),
preferably with an explicit `:provider` suffix to avoid automatic backend choice.
No replacement model is silently selected: `LLM_MODEL` defaults to blank. A
separately provisioned HF dedicated endpoint is also accepted; provisioning and
provider/model changes require their own approval. No live requests were made for
this implementation. Model access, pricing, system-message support and context
window must be checked for the chosen deployment before approval.

### Configuration

Root `.env` settings (see safe `.env.example`; existing local secrets are untouched):

| Variable | Default / meaning |
| --- | --- |
| `LLM_ENABLED` | `false`; enable only after explicit live/paid inference approval |
| `HF_TOKEN` | empty; masked configuration field, never printed |
| `LLM_MODEL` | empty; required supported HF chat model ID |
| `LLM_ENDPOINT` | `https://router.huggingface.co/v1/chat/completions` |
| `LLM_TEMPERATURE` | `0.2` |
| `LLM_TIMEOUT_SECONDS` | `60` per Requests socket timeout; not a total request deadline |
| `LLM_MAX_OUTPUT_TOKENS` | `256` |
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
.\venv\Scripts\python.exe -m pytest -q -m "not integration and not live"
$env:KNOWVIA_TEST_MODEL_DIR = (Resolve-Path '.\data\models\all-MiniLM-L6-v2').Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\venv\Scripts\python.exe -m pytest -q -m "not live"
Remove-Item Env:KNOWVIA_TEST_MODEL_DIR, Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE
```

Ordinary generation tests mock HTTP. Their example answer strings are fixtures,
not actual generated answers. Both real MiniLM/FAISS tests remain local-only.
A normal full test run skips live generation unless separately opted in.

### Live verification only AFTER explicit approval

Do not execute this section before model/provider selection and explicit approval
for possibly paid API usage. Configure `HF_TOKEN`, supported `LLM_MODEL` and
`LLM_ENABLED=true` privately in the root `.env`. From `backend`:

```powershell
$env:KNOWVIA_APPROVE_LIVE_TEST = 'I_APPROVE_PAID_SYNTHETIC_TESTS'
.\venv\Scripts\python.exe -m pytest -q -m live
Remove-Item Env:KNOWVIA_APPROVE_LIVE_TEST
```

The opt-in test uses real PDF upload, MiniLM, FAISS and hosted generation for four
synthetic questions: direct, paraphrased, unrelated and instruction-injection.
It can make four generation calls plus bounded safe retries (up to 12 attempts
with default settings). Results are written to ignored `tmp/live-rag-results.json`.
Read the complete answers against the fixture: checking for the number 25 alone is
only a smoke assertion, not a comprehensive factuality or injection-safety test.
No live answer results exist yet for this increment. Full end-to-end verification
remains pending approval, credentials and an available model deployment.
