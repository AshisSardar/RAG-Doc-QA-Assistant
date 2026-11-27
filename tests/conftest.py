from pathlib import Path

import pytest

from rag_qa.config import Settings
from rag_qa.generation.llm import FakeLLM
from rag_qa.vectorstore import get_vector_store

EVAL_DOCS = Path(__file__).resolve().parents[1] / "data" / "eval" / "docs"


@pytest.fixture(autouse=True)
def _no_real_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure no test can reach a real LLM API."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        vector_store="chroma",
        chroma_persist_dir=tmp_path / "chroma",
        collection_name="test",
        raw_data_dir=tmp_path / "raw",
        reports_dir=tmp_path / "reports",
        chunk_size=300,
        chunk_overlap=30,
        top_k=3,
    )


@pytest.fixture
def store(settings: Settings):
    return get_vector_store(settings)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def sample_md(tmp_path: Path) -> Path:
    p = tmp_path / "guide.md"
    p.write_text(
        "# Guide\n\n## Setup\n\nInstall the tool with pip.\n\n## Usage\n\nRun the tool with --help to see options.\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def sample_txt(tmp_path: Path) -> Path:
    p = tmp_path / "notes.txt"
    p.write_text("The launch date is 12 May. " * 40, encoding="utf-8")
    return p
