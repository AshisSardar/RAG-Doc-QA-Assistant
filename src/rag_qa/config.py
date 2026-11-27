"""Application settings, loaded from environment variables / `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Literal["groq", "anthropic", "fake"] = "groq"
    groq_api_key: str | None = None
    anthropic_api_key: str | None = None
    llm_model: str = "openai/gpt-oss-120b"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_tokens: int = 4096
    judge_model: str = "openai/gpt-oss-20b"

    # Embeddings
    embedding_provider: Literal["fastembed", "fake"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Vector store
    vector_store: Literal["chroma", "pgvector"] = "chroma"
    chroma_persist_dir: Path = Path("./chroma_db")
    pgvector_connection_string: str | None = None
    collection_name: str = "rag_docs"

    # Chunking / retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    retrieval_mode: Literal["similarity", "mmr"] = "similarity"

    # Paths
    raw_data_dir: Path = Path("./data/raw")
    eval_dataset: Path = Path("./data/eval/qa_testset.jsonl")
    reports_dir: Path = Path("./reports")


@lru_cache
def get_settings() -> Settings:
    return Settings()
