# RAG Document Q&A Assistant

Upload documents, ask questions, and get answers grounded **only** in those documents, with a source citation for every claim. If the documents don't contain the answer, the assistant says **"I don't know"** instead of guessing.

**Stack:** Python 3.12 · LangChain · Chroma (pgvector optional) · fastembed (local embeddings) · Groq `gpt-oss-120b` (Claude optional) · FastAPI · pytest

![RAG Document Q&A UI, light theme](docs/screenshots/ui-light.png)

<details>
<summary>Dark theme</summary>

![RAG Document Q&A UI, dark theme](docs/screenshots/ui-dark.png)

</details>

The screenshot shows the three outcomes the system is built for:

| Question | Result |
|---|---|
| How many days per week can employees work remotely? | Correct answer, including its qualifier ("with manager approval"). Cites `employee_handbook.md › Remote Work`. |
| How much does the Pro storage plan cost and how much storage does it include? | Correct answer to both parts ("15 USD per month … 2 TB"). Cites `product_faq.txt`. |
| What is the company's parental leave policy? | The documents don't cover this, so it answers **"I don't know"** with **no sources**. |

## Results

Measured on the bundled test set (`data/eval/qa_testset.jsonl`). It has **9 questions over 2 documents**: 8 answerable and 1 deliberately unanswerable. Run: `python -m rag_qa.eval.run_eval` (2026-11-27).

| Metric | Score | What it measures |
|---|---|---|
| **Recall@4** | **1.000** | Every answerable question had its source document in the top 4 chunks |
| **Hit rate@4** | **1.000** | At least one relevant chunk was retrieved, 8 / 8 |
| **MRR** | **1.000** | The relevant chunk was always ranked **#1** |
| **Precision@4** | **0.625** | Share of the 4 retrieved chunks that are relevant (see note) |
| **Faithfulness** | **1.000** | 9 / 9 answers fully supported by the retrieved text: zero hallucinations |
| **Correctness** | **0.944** | Agreement with the expected answer (8 perfect, 1 partial) |
| **Citation accuracy** | **1.000** | Every cited chunk actually contains the answer |
| **Unanswerable handling** | **1 / 1** | Out-of-scope question answered "I don't know" with no sources |

**How the numbers are computed.** For each question *q*, *R* is the set of relevant sources and *top_k* is the list of retrieved chunks. Each score is averaged over the questions.

```
Recall@k     = |relevant sources found in top_k| / |R|
Precision@k  = (# of top_k chunks that are relevant) / k
MRR          = mean( 1 / rank of first relevant chunk )
Hit rate@k   = mean( 1 if any relevant chunk in top_k else 0 )
```

- **Precision@4 = (4 × 1.00 + 4 × 0.25) / 8 = 5 / 8 = 0.625.** The product FAQ is a single chunk, so with k = 4 the other 3 retrieved chunks necessarily come from the handbook. Precision is therefore capped by the corpus size, not by ranking quality. MRR = 1.0 shows the right chunk is always first.
- **Correctness = (8 × 1.0 + 1 × 0.5) / 9 = 0.944.** The single partial answer ("carried-over leave expires on 31 March") left out the "up to 5 days" limit.
- Answer metrics are scored 0–1 by an LLM judge (`gpt-oss-20b`), which grades all three in one structured call per question. The unanswerable question is excluded from the retrieval metrics.

**Progress.** After the prompt was changed to keep every condition and limit the source states, correctness went from **0.889 → 0.944**. All other metrics held at their previous values.

**Tests:** `pytest` → **26 passed**. Tests use fake embeddings and a fake LLM, so they make no API calls and cost nothing.

**Latency** (local, warm server): about **0.7–1.3 s** per answered question, and **0.3 s** for "I don't know".

## How it works

```
Upload ─► load (PDF pages / DOCX / TXT / MD sections) ─► chunk (1000 / 150 overlap)
       ─► embed locally (bge-small, fastembed) ─► Chroma

Question ─► embed ─► top-k similarity search ─► LLM with strict JSON output
         ─► { answer, cited_chunk_ids } ─► keep only ids that were retrieved ─► answer + sources
```

- **Citations are verified.** The model returns chunk ids through a strict JSON schema. Any id that wasn't actually retrieved is dropped, and "I don't know" answers return no sources.
- **No retrieval, no LLM call.** If nothing is retrieved, the answer is "I don't know" and no tokens are spent.
- **Idempotent ingestion.** Re-uploading an unchanged file is skipped. A changed file has its old chunks replaced, never duplicated.
- **Swappable parts.** The LLM provider (Groq / Anthropic / fake), the embeddings and the vector store (Chroma / pgvector) are all chosen in `.env`.

## Setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt   # exact tested versions (or requirements.txt for latest)
pip install -e .
copy .env.example .env                 # then set GROQ_API_KEY
```

If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\python.exe -m ...` for every command.

## Run the UI

```powershell
.venv\Scripts\python.exe -m uvicorn rag_qa.api.main:app --reload --app-dir src
```

Open **http://127.0.0.1:8000/** for the UI, or **/docs** for the Swagger API. Keep the terminal open while you use it, and press Ctrl+C to stop.

| Endpoint | Purpose |
|---|---|
| `POST /ingest` | Upload files (PDF, DOCX, TXT, MD) |
| `POST /query` | `{question, top_k?}` → `{answer, sources[]}` |
| `GET /documents` | List ingested documents |
| `GET /info` | Non-secret runtime config |
| `GET /health` | Liveness check |

## Test and evaluate

```powershell
pytest                                            # 26 tests, no API calls
python -m rag_qa.eval.run_eval --retrieval-only   # retrieval metrics only, free
python -m rag_qa.eval.run_eval                    # + answers and LLM judge (18 small API calls)
```

Reports are written to `reports/eval_<timestamp>.{json,md}`.

## Privacy note

Embeddings run locally, but each question sends the **top-k retrieved chunks** to the LLM provider (Groq by default). Don't ingest documents you aren't comfortable sending. For offline testing, set `LLM_PROVIDER=fake`. `.env`, uploaded files (`data/raw/`) and the vector database (`chroma_db/`) are gitignored.

See [CLAUDE.md](CLAUDE.md) for the full architecture, configuration and design rules.
