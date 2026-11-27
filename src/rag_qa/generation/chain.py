"""retrieve -> generate (1 LLM call) -> attach sources."""

from dataclasses import dataclass

from rag_qa.generation.llm import LLMClient
from rag_qa.generation.prompts import IDK
from rag_qa.retrieval.retriever import RetrievedChunk, retrieve
from rag_qa.vectorstore.base import SearchMode, VectorStore


@dataclass
class AnswerResult:
    answer: str
    sources: list[RetrievedChunk]  # chunks actually cited
    retrieved: list[RetrievedChunk]  # everything retrieved (used by eval)


def answer_question(
    question: str,
    store: VectorStore,
    llm: LLMClient,
    top_k: int,
    mode: SearchMode = "similarity",
) -> AnswerResult:
    chunks = retrieve(store, question, top_k, mode)
    if not chunks:  # nothing to ground on: skip the LLM call entirely
        return AnswerResult(IDK, [], [])

    out = llm.generate_answer(question, chunks)
    by_id = {c.chunk_id: c for c in chunks}
    # Keep only citations that point at retrieved chunks (drop invented ids), de-duplicated in order.
    cited = [by_id[cid] for cid in dict.fromkeys(out.cited_chunk_ids) if cid in by_id]
    if out.answer.strip().rstrip(".") == IDK:
        cited = []
    return AnswerResult(out.answer, cited, chunks)
