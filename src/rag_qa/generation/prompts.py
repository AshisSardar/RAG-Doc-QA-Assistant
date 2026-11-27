"""Prompts. The system prompt is static so it stays cacheable."""

from rag_qa.retrieval.retriever import RetrievedChunk

IDK = "I don't know"

ANSWER_SYSTEM_PROMPT = f"""You answer questions about a user's documents using only the context blocks provided in the user message.

Each context block starts with a header of the form [chunk_id | source | location].

Rules:
- Use only facts stated in the context blocks. Do not use outside knowledge, and do not guess.
- Put the chunk_id of every block you relied on in cited_chunk_ids. Cite only chunk_ids that appear in the context.
- If the context does not contain the answer, set answer to exactly "{IDK}" and leave cited_chunk_ids empty.
- Answer in one or two complete sentences. Always carry over every condition, limit or qualifier the context states for the fact you report (required approvals, exceptions, caps, the system/portal to use), even if the question does not ask for it.
- Quote figures and names exactly as the context gives them."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.chunk_id} | {c.source} | {c.location}]\n{c.text}" for c in chunks)


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    return f"<context>\n{format_context(chunks)}\n</context>\n\nQuestion: {question}"
