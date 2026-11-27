import pytest

from rag_qa.eval.dataset import load_dataset
from rag_qa.eval.metrics import hit_at_k, precision_at_k, recall_at_k, reciprocal_rank
from rag_qa.retrieval.retriever import RetrievedChunk
from tests.conftest import EVAL_DOCS


def _c(cid: str, src: str) -> RetrievedChunk:
    return RetrievedChunk(cid, "text", src, None, None, None)


CHUNKS = [_c("a1", "a.md"), _c("b1", "b.md"), _c("a2", "a.md"), _c("c1", "c.md")]


def test_source_level_metrics() -> None:
    rel = {"a.md"}
    assert recall_at_k(CHUNKS, rel, 4) == 1.0
    assert precision_at_k(CHUNKS, rel, 4) == 0.5
    assert reciprocal_rank(CHUNKS, rel) == 1.0
    assert hit_at_k(CHUNKS, rel, 1) == 1.0


def test_chunk_level_metrics() -> None:
    rel = {"b1", "c1"}
    assert recall_at_k(CHUNKS, rel, 2) == 0.5
    assert precision_at_k(CHUNKS, rel, 2) == 0.5
    assert reciprocal_rank(CHUNKS, rel) == 0.5
    assert hit_at_k(CHUNKS, {"zzz"}, 4) == 0.0


def test_empty_cases() -> None:
    assert recall_at_k(CHUNKS, set(), 3) == 0.0
    assert precision_at_k([], {"a.md"}, 3) == 0.0
    assert reciprocal_rank(CHUNKS, {"nope"}) == 0.0


def test_sample_testset_loads() -> None:
    items = load_dataset(EVAL_DOCS.parent / "qa_testset.jsonl")
    assert len(items) >= 5
    assert any(not i.answerable for i in items)


def test_dataset_missing_field(tmp_path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text('{"question": "q"}\n')
    with pytest.raises(ValueError):
        load_dataset(p)
