from rag_qa.config import Settings
from rag_qa.ingestion.embeddings import get_embeddings
from rag_qa.vectorstore.base import DocumentInfo, VectorStore


def get_vector_store(settings: Settings) -> VectorStore:
    embeddings = get_embeddings(settings)
    if settings.vector_store == "chroma":
        from rag_qa.vectorstore.chroma_store import ChromaStore

        return ChromaStore(embeddings, str(settings.chroma_persist_dir), settings.collection_name)
    if settings.vector_store == "pgvector":
        if not settings.pgvector_connection_string:
            raise ValueError("PGVECTOR_CONNECTION_STRING is required when VECTOR_STORE=pgvector")
        from rag_qa.vectorstore.pgvector_store import PGVectorStore

        return PGVectorStore(embeddings, settings.pgvector_connection_string, settings.collection_name)
    raise ValueError(f"Unknown vector store: {settings.vector_store}")


__all__ = ["DocumentInfo", "VectorStore", "get_vector_store"]
