"""Ingestion pipeline: load -> chunk -> embed -> store. Idempotent via content hashes."""

from dataclasses import dataclass, field
from pathlib import Path

from rag_qa.config import Settings
from rag_qa.ingestion.chunking import split_documents
from rag_qa.ingestion.loaders import file_hash, load_file
from rag_qa.vectorstore.base import VectorStore


@dataclass
class FileResult:
    source: str
    status: str  # "ingested" | "updated" | "skipped" | "error"
    chunks: int = 0
    error: str | None = None


@dataclass
class IngestReport:
    files: list[FileResult] = field(default_factory=list)

    @property
    def total_chunks(self) -> int:
        return sum(f.chunks for f in self.files)


def ingest_file(path: Path, store: VectorStore, settings: Settings) -> FileResult:
    source = path.name
    try:
        digest = file_hash(path)
        existing = store.get_doc_hash(source)
        if existing == digest:
            return FileResult(source, "skipped")
        docs = load_file(path)
        chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
        if existing is not None:
            store.delete_by_source(source)
        store.add(chunks)
        return FileResult(source, "updated" if existing else "ingested", len(chunks))
    except Exception as exc:  # report per-file errors, keep going
        return FileResult(source, "error", error=str(exc))


def ingest_files(paths: list[Path], store: VectorStore, settings: Settings) -> IngestReport:
    return IngestReport([ingest_file(Path(p), store, settings) for p in paths])
