"""Request / response models."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class Source(BaseModel):
    source: str
    page: int | None = None
    section: str | None = None
    chunk_id: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


class IngestedFile(BaseModel):
    source: str
    status: str
    chunks: int
    error: str | None = None


class IngestResponse(BaseModel):
    files: list[IngestedFile]
    total_chunks: int


class DocumentOut(BaseModel):
    source: str
    doc_hash: str
    chunks: int


class HealthResponse(BaseModel):
    status: str = "ok"


class InfoResponse(BaseModel):
    llm_provider: str
    llm_model: str
    embedding_model: str
    vector_store: str
    top_k: int
    retrieval_mode: str
    chunk_size: int
    chunk_overlap: int
