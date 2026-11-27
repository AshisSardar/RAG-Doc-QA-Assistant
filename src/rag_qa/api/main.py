"""FastAPI app. Only POST /query calls the LLM."""

import threading
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from rag_qa.api.schemas import (
    DocumentOut,
    HealthResponse,
    InfoResponse,
    IngestedFile,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    Source,
)
from rag_qa.config import Settings, get_settings
from rag_qa.generation.chain import answer_question
from rag_qa.generation.llm import LLMClient, LLMProviderError, LLMRateLimit, LLMRefusal, get_llm
from rag_qa.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_qa.ingestion.pipeline import ingest_files
from rag_qa.vectorstore import VectorStore, get_vector_store

app = FastAPI(title="RAG Document Q&A Assistant", version="0.1.0")

UI_FILE = Path(__file__).parent / "static" / "index.html"


# FastAPI runs sync dependencies in a thread pool, so the first requests after startup
# (e.g. the UI's GET /documents and POST /ingest) can build the store concurrently.
# lru_cache alone doesn't prevent that, and Chroma's client start-up is not thread-safe:
# a racing second client corrupts Chroma's shared system cache and every later request
# fails with HTTP 500. The lock makes each singleton build exactly once.
_init_lock = threading.Lock()


@lru_cache
def _store_unlocked() -> VectorStore:
    return get_vector_store(get_settings())


@lru_cache
def _llm_unlocked() -> LLMClient:
    return get_llm(get_settings())


def _store() -> VectorStore:
    with _init_lock:
        return _store_unlocked()


def _llm() -> LLMClient:
    with _init_lock:
        return _llm_unlocked()


def store_dep() -> VectorStore:
    return _store()


def llm_dep() -> LLMClient:
    return _llm()


SettingsDep = Annotated[Settings, Depends(get_settings)]
StoreDep = Annotated[VectorStore, Depends(store_dep)]
LLMDep = Annotated[LLMClient, Depends(llm_dep)]


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    """Interactive test UI (static HTML that calls the endpoints below)."""
    return FileResponse(UI_FILE)


@app.get("/info", response_model=InfoResponse)
def info(settings: SettingsDep) -> InfoResponse:
    """Non-secret runtime config, shown in the UI."""
    return InfoResponse(
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        embedding_model=f"{settings.embedding_provider}:{settings.embedding_model}",
        vector_store=settings.vector_store,
        top_k=settings.top_k,
        retrieval_mode=settings.retrieval_mode,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/ingest", response_model=IngestResponse)
def ingest(files: Annotated[list[UploadFile], File()], settings: SettingsDep, store: StoreDep) -> IngestResponse:
    raw_dir = Path(settings.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type: {name}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
        dest = raw_dir / name
        dest.write_bytes(f.file.read())
        paths.append(dest)
    report = ingest_files(paths, store, settings)
    return IngestResponse(
        files=[IngestedFile(**vars(r)) for r in report.files],
        total_chunks=report.total_chunks,
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, settings: SettingsDep, store: StoreDep, llm: LLMDep) -> QueryResponse:
    try:
        result = answer_question(req.question, store, llm, req.top_k or settings.top_k, settings.retrieval_mode)
    except LLMRefusal as exc:
        raise HTTPException(422, f"The model declined to answer: {exc}") from exc
    except LLMRateLimit as exc:
        raise HTTPException(429, "LLM rate limit reached, retry later") from exc
    except LLMProviderError as exc:
        raise HTTPException(502, f"LLM provider error: {exc}") from exc

    return QueryResponse(
        answer=result.answer,
        sources=[
            Source(source=c.source, page=c.page, section=c.section, chunk_id=c.chunk_id, snippet=c.text[:300])
            for c in result.sources
        ],
    )


@app.get("/documents", response_model=list[DocumentOut])
def documents(store: StoreDep) -> list[DocumentOut]:
    return [DocumentOut(**vars(d)) for d in store.list_documents()]
