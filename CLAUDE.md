# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project overview

**RAG Document Q&A Assistant**: a retrieval-augmented generation (RAG) service. Users upload documents, then ask questions. The system answers using only the retrieved content and cites the sources it used.

Goals:
1. **Ingestion pipeline:** load documents → split them into chunks → embed the chunks → store them in a vector database.
2. **Question answering:** retrieve the top-k relevant chunks → generate an answer → return it with **source citations** (document, page or section, chunk id).
3. **Evaluation:** measure retrieval quality and answer quality on a fixed test set, and track the results over time.
4. **Serving:** expose the pipeline through a **FastAPI** endpoint.

## Tech stack

- **Python 3.12.** Use the venv in `.venv/`; don't use the global Python.
- **LangChain** (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-postgres`) for the `Document` / `Embeddings` types, text splitters and vector store wrappers. `langchain-community` is **not** used (it's being sunset): PDF and DOCX are read directly with `pypdf` and `docx2txt`, and `FastEmbedEmbeddings` in `ingestion/embeddings.py` wraps `fastembed` directly. Retrieval and the answer chain are plain Python (`retrieval/retriever.py`, `generation/chain.py`), not LangChain chains.
- **Vector store:** **Chroma**, persisted locally, is the default for development. **pgvector** (Postgres) is the production option. Keep the store behind one interface so the two can be swapped through config.
- **LLM:** **Groq** is the default (`LLM_PROVIDER=groq`, official `groq` SDK). Answers use `openai/gpt-oss-120b` and the eval judge uses `openai/gpt-oss-20b`, both with JSON-schema structured output. **Anthropic Claude** (`LLM_PROVIDER=anthropic`, `anthropic` SDK) is still available as an option. Both are called directly, without a LangChain wrapper.
- **Embeddings:** **fastembed** (`BAAI/bge-small-en-v1.5`), which runs locally on ONNX/CPU, needs no API key and costs nothing. Add other providers (e.g. Voyage) to the `get_embeddings` factory.
- **FastAPI** + **Uvicorn** to serve the API and the test UI. **Pydantic** for request and response schemas and for settings.
- **UI:** a single static HTML page (vanilla HTML/CSS/JS, no framework, no build step), served by FastAPI at `/`.
- **pytest** for tests.

## Environment setup (Windows / PowerShell)

```powershell
# One-time: allow local scripts so the venv can activate
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

py -3.12 -m venv .venv          # already created
.venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt   # exact tested versions (requirements.txt = loose minimums)
pip install -e .                # installs the rag_qa package (src layout, see pyproject.toml)
copy .env.example .env          # then set GROQ_API_KEY (or ANTHROPIC_API_KEY)
```

If activation fails, call `.venv\Scripts\python.exe` directly. Never install packages into another project's venv. The global `python` on this machine may point to a different project.

## Project layout

```
src/rag_qa/
  config.py          # Pydantic Settings: loaded from .env
  ingestion/
    loaders.py       # PDF (pypdf) / DOCX (docx2txt) / TXT / MD -> LangChain Documents
    chunking.py      # text splitting (chunk size/overlap configurable)
    embeddings.py    # FastEmbedEmbeddings (direct fastembed) + factory (fastembed | fake)
    pipeline.py      # load -> chunk -> embed -> store, idempotent via doc_hash + chunk_id
  vectorstore/
    base.py          # VectorStore Protocol (add, search, delete_by_source, get_doc_hash, list_documents)
    __init__.py      # get_vector_store(settings) factory (VECTOR_STORE=chroma|pgvector)
    chroma_store.py
    pgvector_store.py
  retrieval/
    retriever.py     # top-k / MMR retrieval, optional reranker hook (none built yet)
  generation/
    prompts.py       # grounded answer prompt that requires citations
    llm.py           # LLMClient Protocol, GroqLLM, AnthropicLLM, FakeLLM, get_llm / get_judge factories
    chain.py         # retrieve -> generate -> attach sources
  api/
    main.py          # FastAPI app: endpoints + GET / serves the UI; lock-guarded store/LLM singletons
    schemas.py       # request/response models
    static/
      index.html     # self-contained test UI (inline CSS + JS)
  eval/
    dataset.py       # load test set
    metrics.py       # retrieval metrics (pure) + LLM-judge answer metrics
    run_eval.py      # CLI entry point, writes reports/eval_<timestamp>.json + .md
data/
  raw/               # source documents (gitignored)
  eval/              # qa_testset.jsonl + docs/ sample corpus (committed; gitignore exception)
reports/             # eval reports (gitignored)
chroma_db/           # local Chroma data (gitignored)
tests/               # pytest; fakes only, no API calls
  conftest.py        # fake settings/store/LLM fixtures
  test_ingestion.py  # loaders (incl. generated PDF/DOCX), chunk metadata, idempotent re-ingest
  test_chain.py      # citations filtering, "I don't know" handling
  test_metrics.py    # retrieval metric math, dataset loading
  test_api.py        # endpoints, UI served, /info has no secrets, store built once under concurrency
docs/screenshots/    # README screenshots (ui-light.png, ui-dark.png), sample corpus only
pyproject.toml       # package + pytest config (pythonpath=src)
requirements.txt     # loose minimum versions
requirements.lock.txt # exact versions verified working (pip freeze, no editable/local paths)
```

## Key design rules

- **Citations are mandatory.** Every chunk carries metadata: `source` (file name), `page` or `section`, and `chunk_id`. Answers return a `sources` list built from the chunks actually used.
- **Grounded answers.** The prompt instructs the model to answer only from the retrieved context. If the context doesn't contain the answer, the model must say "I don't know" rather than guess.
- **Qualified answers.** Answers are one or two sentences and must carry over every condition, limit or qualifier the context states for the reported fact (approvals, exceptions, caps, which system/portal to use), and quote figures and names exactly. This rule lives in `ANSWER_SYSTEM_PROMPT` in `generation/prompts.py`; keep that prompt static so it stays cacheable.
- **Config over hardcoding.** Chunk size and overlap, top-k, the embedding model, the LLM model and the vector store backend all come from `config.py` / `.env`.
- **Swappable providers.** Choose the LLM and the embedding model through factories so they can be changed without touching the pipeline code.
- **Idempotent ingestion.** Re-ingesting the same file must not create duplicate chunks. Each file gets a `doc_hash` (sha256 of its bytes) and each chunk gets `chunk_id = sha256(source|page-or-section|text)[:16]`, which is used as the vector store id. An unchanged file is skipped. A changed file has its old chunks deleted and is then re-added.
- **Citation locations by file type.** PDF: `page` (1-indexed, one Document per page). Markdown: `section` = the heading path, e.g. `Handbook > Leave Policy > Annual Leave`. TXT and DOCX: neither (the source shows the file name and `chunk_id` only).
- **Similarity scores.** The Chroma collection uses cosine distance. `search` returns `1 - distance` (higher is better). MMR results have `score=None`.
- **Thread-safe singletons.** FastAPI runs sync dependencies in a thread pool, so the first requests (the UI fires `/documents` and `/ingest` close together) can race. Chroma's client start-up is not thread-safe, and a race corrupts its shared system cache, after which every request returns HTTP 500 until restart. `api/main.py` builds the store and LLM once under `_init_lock`. Keep any new lazily-built shared resource behind that lock. `test_store_singleton_is_built_once_under_concurrency` covers this.
- **Citations are verified.** The LLM returns `cited_chunk_ids` through structured output. The chain drops any id that wasn't retrieved, and an "I don't know" answer returns no sources. If nothing is retrieved, the chain answers "I don't know" without calling the LLM.

## LLM calls

The table shows which steps call an LLM. **Only two steps cost money:** a live `/query` and the eval. Which provider is used depends on `LLM_PROVIDER` (default `groq`).

| Step | LLM call? | Model (env var) | Where |
|---|---|---|---|
| Load / chunk files | No | – | `ingestion/loaders.py`, `chunking.py` |
| Embed chunks and queries | No (local embedding model) | fastembed (`EMBEDDING_MODEL`) | `ingestion/embeddings.py` |
| Vector store add/search, `/ingest`, `/documents`, `/health` | No | – | `vectorstore/`, `api/main.py` |
| `POST /query`: answer generation | **Yes, 1 call per question** (skipped if nothing is retrieved) | `openai/gpt-oss-120b` (`LLM_MODEL`, `LLM_EFFORT`) | `generation/llm.py` `get_llm` → `GroqLLM` / `AnthropicLLM` |
| Eval retrieval metrics (Recall@k, Precision@k, MRR, hit rate) | No | – | `eval/metrics.py` |
| Eval answer generation | **Yes, 1 call per question** (not with `--retrieval-only`) | `LLM_MODEL` | `eval/run_eval.py` |
| Eval faithfulness / correctness / citation accuracy | **Yes, 1 judge call per question** (not with `--no-judge`) | `openai/gpt-oss-20b` (`JUDGE_MODEL`) | `eval/metrics.py` `judge_answer` via `get_judge` |
| Unit tests | **Never** | `FakeLLM` + `DeterministicFakeEmbedding` | `tests/` |

Call details. Every provider implements `structured(system, user, schema)`, which makes one call and returns a validated Pydantic object:
- `GroqLLM`: `client.chat.completions.create(...)` with `response_format={"type": "json_schema", "strict": True}`. `reasoning_effort` comes from `LLM_EFFORT` (`xhigh`/`max` map to `high`). `temperature=0`.
- `AnthropicLLM`: `client.beta.messages.parse(...)` with a Pydantic `output_format`, `output_config.effort`, and the server-side refusal fallback (`fallbacks="default"`).
- Provider errors are mapped to `LLMRefusal` (HTTP 422), `LLMRateLimit` (HTTP 429) and `LLMProviderError` (HTTP 502). The API handles only these, never SDK-specific exceptions.
- All LLM calls go through `generation/llm.py`. Don't add direct SDK calls anywhere else.
- The UI makes no LLM calls itself. It only calls the API endpoints, so each question asked in the UI is one `/query` call.

## API

| Method | Path        | Purpose                                                 |
|--------|-------------|---------------------------------------------------------|
| POST   | `/ingest`   | Upload one or more files, then chunk, embed and store them |
| POST   | `/query`    | `{question, top_k?}` → `{answer, sources[]}`            |
| GET    | `/documents`| List ingested documents                                  |
| GET    | `/health`   | Liveness check                                           |
| GET    | `/`         | Interactive test UI (`api/static/index.html`: upload, document list, ask with cited sources) |
| GET    | `/info`     | Non-secret runtime config (provider, models, top_k, chunking), shown in the UI |

Run locally: `uvicorn rag_qa.api.main:app --reload --app-dir src`, then open http://127.0.0.1:8000/ for the UI or http://127.0.0.1:8000/docs for Swagger. The UI is served by this same server, so if http://127.0.0.1:8000/ doesn't load, the server isn't running: start it with the command above (or `.venv\Scripts\python.exe -m uvicorn ...` if the venv isn't activated). If port 8000 is already taken, check whether it's already this app (`curl localhost:8000/info`) before starting another copy, or pass `--port 8001`.

`/info` must never return secrets (API keys, connection strings). `test_info_has_no_secrets` checks this.

## Test UI (`src/rag_qa/api/static/index.html`)

- **Layout:**
  - A sticky header: brand, a status pill that polls `/health` every 15 s, a link to the API docs, and a light/dark toggle.
  - A config strip, filled from `/info`.
  - A two-column grid: the sidebar holds (1) Upload and (2) Library, and (3) is the chat panel. Under 960px it collapses to one column.
- **Chat:**
  - Questions and answers appear as a conversation.
  - Each answer shows latency, source count and top_k, and has a Copy button.
  - Sources are collapsible `<details>` cards (file, page or section, `chunk_id`, snippet).
  - "I don't know" answers use the warning style, and errors use the error style.
  - The input auto-grows. Enter sends, Shift+Enter adds a new line.
- **Rules for editing it:**
  - Keep it a single file with inline CSS and JS. No frameworks, no build step, and no external fonts, scripts or CDNs.
  - Use the CSS tokens on `:root` (colours, `--s1`..`--s8` spacing, radii) rather than hard-coded values. Dark mode is defined twice: under `:root[data-theme="dark"]` and under `prefers-color-scheme` (guarded by `:root:not([data-theme="light"])`). Update both together.
  - Pass all API data through `esc()` before inserting it into HTML.
  - `localStorage` is only for per-browser conveniences (currently the theme). It's wrapped in try/catch. Never use it for app data.
  - `test_ui_served` checks that the page contains `RAG Document Q&amp;A`. Keep that title.
  - It only uses the documented endpoints. If you change an API response shape, update the UI in the same change.

## Evaluation

- **Test set:** `data/eval/qa_testset.jsonl`. Each line holds `question`, `expected_answer` and `relevant_sources` (the ids of the documents or chunks that hold the answer).
- **Retrieval metrics:** Recall@k, Precision@k, MRR / hit rate.
- **Answer metrics:**
  - **Faithfulness:** is the answer supported by the retrieved context?
  - **Answer relevance / correctness:** compared against `expected_answer`, using an LLM judge or a framework such as RAGAS.
  - **Citation accuracy:** do the cited sources contain the answer?
- The judge scores all three answer metrics in **one** structured call per question (`JudgeScores`). Questions with empty `relevant_sources` are "unanswerable" (expected answer "I don't know") and are left out of the retrieval metrics.
- Run with `python -m rag_qa.eval.run_eval`. It ingests `data/eval/docs/` into a separate `<COLLECTION_NAME>_eval` collection, then writes `reports/eval_<timestamp>.json` (per-question rows) and `.md` (config snapshot + averages), so you can compare chunking and retrieval settings.
  - `--retrieval-only`: no LLM calls, free. `--no-judge`: answers only. Also `--top-k N`, `--limit N`, `--dataset`, `--docs-dir`.
- When you change chunking, embeddings, retrieval or the answer prompt, re-run the evaluation and report the metric changes against the baseline below.
- **Current baseline:** sample corpus, 9 questions, Groq `gpt-oss-120b` answers + `gpt-oss-20b` judge, chunk 1000/150, top_k 4, similarity.

  | Recall@4 | Precision@4 | MRR | Hit rate | Faithfulness | Correctness | Citation accuracy |
  |---|---|---|---|---|---|---|
  | 1.0 | 0.625 | 1.0 | 1.0 | 1.0 | 0.944 | 1.0 |

  Measured 2026-11-27 (`reports/eval_20261127_235736`), after the "qualified answers" prompt rule; correctness was 0.889 before it. Precision = (4 × 1.0 + 4 × 0.25) / 8: the FAQ is one chunk, so top_k 4 always returns 3 handbook chunks for FAQ questions. Correctness = (8 × 1.0 + 0.5) / 9: the carry-over answer left out "up to 5 days". When the baseline changes, update both this table and the Results section of README.md.

## Commands

```powershell
pytest                                   # run tests
python -m rag_qa.eval.run_eval --retrieval-only   # free: retrieval metrics only
python -m rag_qa.eval.run_eval           # full evaluation (answer + judge LLM calls)
uvicorn rag_qa.api.main:app --reload --app-dir src   # API + UI at http://127.0.0.1:8000/
```

If the venv isn't activated, prefix each command with `.venv\Scripts\python.exe -m` (e.g. `.venv\Scripts\python.exe -m pytest`).

**Manual end-to-end testing without touching real data:** set `CHROMA_PERSIST_DIR` and `RAW_DATA_DIR` to a temp folder (environment variables override `.env`), then start the server on another port, e.g. `--port 8001`. Ingest the files in `data/eval/docs/`, then check:
- Re-ingesting the same files reports `skipped`.
- An edited file reports `updated` and its answers change.
- An off-topic question returns "I don't know" with no sources.

## Environment variables (`.env`, template in `.env.example`)

- LLM: `LLM_PROVIDER=groq|anthropic|fake`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `LLM_MODEL=openai/gpt-oss-120b`, `LLM_EFFORT=low|medium|high` (Anthropic also accepts `xhigh|max`), `LLM_MAX_TOKENS`, `JUDGE_MODEL=openai/gpt-oss-20b`. For Claude, use `LLM_MODEL=claude-opus-5-5` and `JUDGE_MODEL=claude-sonnet-5-5`.
- Embeddings: `EMBEDDING_PROVIDER=fastembed|fake`, `EMBEDDING_MODEL`
- Store: `VECTOR_STORE=chroma|pgvector`, `CHROMA_PERSIST_DIR`, `PGVECTOR_CONNECTION_STRING`, `COLLECTION_NAME`
- Retrieval: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `RETRIEVAL_MODE=similarity|mmr`
- Paths: `RAW_DATA_DIR`, `EVAL_DATASET`, `REPORTS_DIR`

`.env` holds your real values and secrets and is gitignored. `.env.example` is the committed template with the same keys and no secrets. When you add a setting, add it to both `config.py` and `.env.example`.

Never commit `.env` or anything under `data/raw/`.

**Secrets:** never put API keys in code, `.env.example`, tests, docs or chat messages. If a key is exposed, rotate it with the provider and update only `.env`. Never print key values when checking configuration: check presence and length only.

## Conventions

- Use type hints everywhere. Keep functions small and testable.
- Unit tests must not call real LLM or embedding APIs. Use fakes: the `settings` fixture in `tests/conftest.py` sets `llm_provider="fake"` and `embedding_provider="fake"`, and an autouse fixture unsets `GROQ_API_KEY` and `ANTHROPIC_API_KEY`. API tests override the `get_settings`, `store_dep` and `llm_dep` dependencies.
- When you add a dependency, also add it to `requirements.txt`, then regenerate `requirements.lock.txt` with `pip freeze --exclude-editable` (strip any line containing a local path).
- **README screenshots** must show only the sample corpus (`data/eval/docs/`), never real user documents. Capture them against an isolated server (temp `CHROMA_PERSIST_DIR` / `RAW_DATA_DIR`, another port), as in "Manual end-to-end testing" above.

## Known limitations / TODO

- **pgvector backend:** written but not yet tested against a real Postgres. `list_documents` and `delete_by_source` use a metadata-filtered similarity search, so they're fine for small collections. Replace them with direct SQL if collections grow.
- **No reranker:** `retrieve()` has a `reranker` hook, but none is implemented.
- **DOCX/TXT citations** have no page or section. Splitting on headings for DOCX would improve them.
- **No auth or upload size limit** on the API. It's intended for local use only. Add both before deploying.
