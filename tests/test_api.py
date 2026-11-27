import pytest
from fastapi.testclient import TestClient

from rag_qa.api.main import app, llm_dep, store_dep
from rag_qa.config import get_settings


@pytest.fixture
def client(settings, store, fake_llm):
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[store_dep] = lambda: store
    app.dependency_overrides[llm_dep] = lambda: fake_llm
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_ingest_query_documents(client, sample_md) -> None:
    files = [("files", ("guide.md", sample_md.read_bytes(), "text/markdown"))]
    r = client.post("/ingest", files=files)
    assert r.status_code == 200
    body = r.json()
    assert body["files"][0]["status"] == "ingested" and body["total_chunks"] > 0

    # Re-upload: idempotent
    r2 = client.post("/ingest", files=files).json()
    assert r2["files"][0]["status"] == "skipped" and r2["total_chunks"] == 0

    docs = client.get("/documents").json()
    assert docs == [{"source": "guide.md", "doc_hash": docs[0]["doc_hash"], "chunks": body["total_chunks"]}]

    q = client.post("/query", json={"question": "How do I install?", "top_k": 2}).json()
    assert q["answer"]
    assert q["sources"] and q["sources"][0]["source"] == "guide.md"
    assert {"chunk_id", "section", "page", "snippet"} <= q["sources"][0].keys()


def test_ingest_rejects_unsupported(client) -> None:
    r = client.post("/ingest", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 415


def test_query_validation(client) -> None:
    assert client.post("/query", json={"question": ""}).status_code == 422


def test_ui_served(client) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "RAG Document Q&amp;A" in r.text


def test_store_singleton_is_built_once_under_concurrency(monkeypatch) -> None:
    """Concurrent first requests must not build the vector store twice (Chroma start-up races)."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from rag_qa.api import main

    builds: list[object] = []

    def slow_factory(_settings):
        time.sleep(0.2)  # widen the race window, like a real Chroma + embedding model start-up
        obj = object()
        builds.append(obj)
        return obj

    monkeypatch.setattr(main, "get_vector_store", slow_factory)
    main._store_unlocked.cache_clear()
    barrier = threading.Barrier(8)

    def call():
        barrier.wait()
        return main.store_dep()

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: call(), range(8)))
    finally:
        main._store_unlocked.cache_clear()

    assert len(builds) == 1
    assert all(r is builds[0] for r in results)


def test_info_has_no_secrets(client) -> None:
    body = client.get("/info").json()
    assert body["llm_provider"] == "fake"
    assert not any("key" in k for k in body)
