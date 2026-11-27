"""Top-k / MMR retrieval over the vector store. No LLM calls."""

from collections.abc import Callable
from dataclasses import dataclass

from rag_qa.vectorstore.base import SearchMode, VectorStore


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    page: int | None
    section: str | None
    score: float | None

    @property
    def location(self) -> str:
        if self.page is not None:
            return f"page {self.page}"
        return self.section or "-"


# Optional hook: reorders/filters chunks for a question (e.g. a cross-encoder).
Reranker = Callable[[str, list[RetrievedChunk]], list[RetrievedChunk]]


def retrieve(
    store: VectorStore,
    question: str,
    top_k: int,
    mode: SearchMode = "similarity",
    reranker: Reranker | None = None,
) -> list[RetrievedChunk]:
    results = store.search(question, k=top_k, mode=mode)
    chunks = [
        RetrievedChunk(
            chunk_id=d.metadata["chunk_id"],
            text=d.page_content,
            source=d.metadata["source"],
            page=d.metadata.get("page"),
            section=d.metadata.get("section"),
            score=score,
        )
        for d, score in results
    ]
    return reranker(question, chunks)[:top_k] if reranker else chunks
