"""Vector store interface shared by the Chroma and pgvector backends."""

from dataclasses import dataclass
from typing import Literal, Protocol

from langchain_core.documents import Document

SearchMode = Literal["similarity", "mmr"]


@dataclass
class DocumentInfo:
    source: str
    doc_hash: str
    chunks: int


class VectorStore(Protocol):
    def add(self, chunks: list[Document]) -> None:
        """Upsert chunks keyed by `metadata["chunk_id"]`."""

    def search(self, query: str, k: int, mode: SearchMode = "similarity") -> list[tuple[Document, float | None]]:
        """Return the top-k chunks with a relevance score (None for MMR)."""

    def delete_by_source(self, source: str) -> None: ...

    def get_doc_hash(self, source: str) -> str | None: ...

    def list_documents(self) -> list[DocumentInfo]: ...


def summarize_metadatas(metadatas: list[dict]) -> list[DocumentInfo]:
    docs: dict[str, DocumentInfo] = {}
    for m in metadatas:
        src = m["source"]
        info = docs.setdefault(src, DocumentInfo(src, m.get("doc_hash", ""), 0))
        info.chunks += 1
    return sorted(docs.values(), key=lambda d: d.source)
