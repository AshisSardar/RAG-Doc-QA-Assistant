"""Chroma backend (local, persisted)."""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_qa.vectorstore.base import DocumentInfo, SearchMode, summarize_metadatas


class ChromaStore:
    def __init__(self, embeddings: Embeddings, persist_dir: str, collection_name: str) -> None:
        self._db = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Document]) -> None:
        if not chunks:
            return
        ids = [c.metadata["chunk_id"] for c in chunks]
        self._db.delete(ids=ids)  # upsert semantics: never duplicate a chunk id
        self._db.add_documents(chunks, ids=ids)

    def search(self, query: str, k: int, mode: SearchMode = "similarity") -> list[tuple[Document, float | None]]:
        if mode == "mmr":
            return [(d, None) for d in self._db.max_marginal_relevance_search(query, k=k, fetch_k=max(20, 4 * k))]
        # Cosine distance -> similarity in [-1, 1]; higher is better.
        return [(d, 1.0 - dist) for d, dist in self._db.similarity_search_with_score(query, k=k)]

    def delete_by_source(self, source: str) -> None:
        ids = self._db.get(where={"source": source}, include=[])["ids"]
        if ids:
            self._db.delete(ids=ids)

    def get_doc_hash(self, source: str) -> str | None:
        res = self._db.get(where={"source": source}, limit=1, include=["metadatas"])
        return res["metadatas"][0].get("doc_hash") if res["metadatas"] else None

    def list_documents(self) -> list[DocumentInfo]:
        return summarize_metadatas(self._db.get(include=["metadatas"])["metadatas"])

    def count(self) -> int:
        return len(self._db.get(include=[])["ids"])
