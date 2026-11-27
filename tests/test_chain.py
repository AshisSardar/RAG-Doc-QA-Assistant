from rag_qa.generation.chain import answer_question
from rag_qa.generation.llm import FakeLLM
from rag_qa.generation.prompts import IDK, build_user_message
from rag_qa.ingestion.pipeline import ingest_files
from rag_qa.retrieval.retriever import retrieve


def test_empty_store_says_idk_without_llm_call(store, fake_llm: FakeLLM) -> None:
    result = answer_question("anything?", store, fake_llm, top_k=3)
    assert result.answer == IDK and result.sources == []
    assert fake_llm.calls == 0


def test_answer_cites_retrieved_chunk(store, settings, sample_md, fake_llm) -> None:
    ingest_files([sample_md], store, settings)
    result = answer_question("How do I install?", store, fake_llm, top_k=2)
    assert fake_llm.calls == 1
    assert len(result.sources) == 1
    assert result.sources[0].chunk_id in {c.chunk_id for c in result.retrieved}
    assert result.sources[0].source == "guide.md"


def test_invented_citations_are_dropped(store, settings, sample_md) -> None:
    ingest_files([sample_md], store, settings)
    real = retrieve(store, "install", 1)[0].chunk_id
    llm = FakeLLM(answer="Use pip.", cited=["made-up-id", real, real])
    result = answer_question("install", store, llm, top_k=2)
    assert [c.chunk_id for c in result.sources] == [real]


def test_idk_answer_has_no_sources(store, settings, sample_md) -> None:
    ingest_files([sample_md], store, settings)
    real = retrieve(store, "x", 1)[0].chunk_id
    result = answer_question("x", store, FakeLLM(answer=IDK, cited=[real]), top_k=2)
    assert result.sources == []


def test_prompt_tags_chunks_with_ids(store, settings, sample_md) -> None:
    ingest_files([sample_md], store, settings)
    chunks = retrieve(store, "setup", 2)
    msg = build_user_message("setup?", chunks)
    assert all(f"[{c.chunk_id} | guide.md |" in msg for c in chunks)
