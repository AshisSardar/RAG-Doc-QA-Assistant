"""Retrieval metrics (pure math, no LLM) and answer metrics (LLM judge)."""

from pydantic import BaseModel, Field

from rag_qa.generation.llm import LLMClient
from rag_qa.generation.prompts import format_context
from rag_qa.retrieval.retriever import RetrievedChunk

# ---------- Retrieval metrics (no LLM) ----------


def is_relevant(chunk: RetrievedChunk, relevant: set[str]) -> bool:
    """A chunk is relevant if its chunk_id or its source file is listed as relevant."""
    return chunk.chunk_id in relevant or chunk.source in relevant


def _matched_targets(chunks: list[RetrievedChunk], relevant: set[str]) -> set[str]:
    found: set[str] = set()
    for c in chunks:
        found |= {r for r in relevant if r in (c.chunk_id, c.source)}
    return found


def recall_at_k(chunks: list[RetrievedChunk], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(_matched_targets(chunks[:k], relevant)) / len(relevant)


def precision_at_k(chunks: list[RetrievedChunk], relevant: set[str], k: int) -> float:
    top = chunks[:k]
    if not top:
        return 0.0
    return sum(is_relevant(c, relevant) for c in top) / len(top)


def reciprocal_rank(chunks: list[RetrievedChunk], relevant: set[str]) -> float:
    for rank, c in enumerate(chunks, 1):
        if is_relevant(c, relevant):
            return 1.0 / rank
    return 0.0


def hit_at_k(chunks: list[RetrievedChunk], relevant: set[str], k: int) -> float:
    return 1.0 if any(is_relevant(c, relevant) for c in chunks[:k]) else 0.0


# ---------- Answer metrics (LLM judge: 1 call per question) ----------

JUDGE_SYSTEM_PROMPT = """You grade answers produced by a retrieval-augmented Q&A system. Score each criterion from 0.0 to 1.0.

- faithfulness: is every claim in the ANSWER supported by the RETRIEVED CONTEXT? An answer of "I don't know" is fully faithful (1.0).
- correctness: does the ANSWER convey the same facts as the EXPECTED ANSWER? If the expected answer is "I don't know", score 1.0 only if the answer also declines.
- citation_accuracy: do the CITED CHUNKS actually contain the information in the answer? If nothing is cited and the answer is "I don't know", score 1.0. If the answer makes claims but cites nothing, score 0.0.

Give one short reason covering all three scores."""


class JudgeScores(BaseModel):
    faithfulness: float = Field(ge=0, le=1)
    correctness: float = Field(ge=0, le=1)
    citation_accuracy: float = Field(ge=0, le=1)
    reason: str


def judge_answer(
    judge: LLMClient,
    question: str,
    expected_answer: str,
    answer: str,
    retrieved: list[RetrievedChunk],
    cited: list[RetrievedChunk],
) -> JudgeScores:
    user = (
        f"QUESTION:\n{question}\n\nEXPECTED ANSWER:\n{expected_answer}\n\nANSWER:\n{answer}\n\n"
        f"RETRIEVED CONTEXT:\n{format_context(retrieved) or '(none)'}\n\n"
        f"CITED CHUNKS:\n{format_context(cited) or '(none)'}"
    )
    return judge.structured(JUDGE_SYSTEM_PROMPT, user, JudgeScores)
