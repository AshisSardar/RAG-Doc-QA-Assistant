"""pgvector (Postgres) backend for production."""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_qa.vectorstore.base import DocumentInfo, SearchMode, summarize_metadatas


class PGVectorStore:
    def __init__(self, embeddings: Embeddings, connection_string: str, collection_name: str) -> None:
        from langchain_postgres import PGVector

        self._db = PGVector(
            embeddings=embeddings,
            connection=connection_string,
            collection_name=collection_name,
            use_jsonb=True,
        )

    def add(self, chunks: list[Document]) -> None:
        if chunks:
            # PGVector upserts on id, so re-adding a chunk id replaces it.
            self._db.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])

    def search(self, query: str, k: int, mode: SearchMode = "similarity") -> list[tuple[Document, float | None]]:
        if mode == "mmr":
            return [(d, None) for d in self._db.max_marginal_relevance_search(query, k=k, fetch_k=max(20, 4 * k))]
        return self._db.similarity_search_with_relevance_scores(query, k=k)

    def _ids_for_source(self, source: str) -> list[str]:
        docs = self._db.similarity_search("", k=10_000, filter={"source": {"$eq": source}})
        return [d.metadata["chunk_id"] for d in docs]

    def delete_by_source(self, source: str) -> None:
        ids = self._ids_for_source(source)
        if ids:
            self._db.delete(ids=ids)

    def get_doc_hash(self, source: str) -> str | None:
        docs = self._db.similarity_search("", k=1, filter={"source": {"$eq": source}})
        return docs[0].metadata.get("doc_hash") if docs else None

    def list_documents(self) -> list[DocumentInfo]:
        docs = self._db.similarity_search("", k=100_000)
        return summarize_metadatas([d.metadata for d in docs])
