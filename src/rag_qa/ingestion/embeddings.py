"""Embedding model factory. No LLM calls: fastembed runs locally (ONNX, CPU)."""

from typing import Any

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from rag_qa.config import Settings


class FastEmbedEmbeddings(Embeddings):
    """LangChain `Embeddings` backed directly by `fastembed.TextEmbedding`.

    Documents use `embed()` and queries use `query_embed()`, matching the former
    langchain-community wrapper, so vectors already stored stay compatible.
    """

    def __init__(self, model_name: str, batch_size: int = 256) -> None:
        from fastembed import TextEmbedding

        self._model: Any = TextEmbedding(model_name=model_name)
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [e.tolist() for e in self._model.embed(texts, batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "fastembed":
        return FastEmbedEmbeddings(model_name=settings.embedding_model)
    if settings.embedding_provider == "fake":
        return DeterministicFakeEmbedding(size=64)
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
