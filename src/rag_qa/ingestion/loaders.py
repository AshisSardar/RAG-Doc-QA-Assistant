"""Load PDF / DOCX / TXT / MD files into LangChain Documents with citation metadata."""

import hashlib
from pathlib import Path

import docx2txt
from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedFileType(ValueError):
    pass


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_file(path: str | Path) -> list[Document]:
    """Load one file. Every Document gets `source` (file name) and `doc_hash`."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"Unsupported file type: {ext} ({path.name})")

    if ext == ".pdf":
        # One Document per page, with human 1-indexed page numbers.
        reader = PdfReader(str(path))
        docs = [
            Document(page_content=page.extract_text() or "", metadata={"page": i})
            for i, page in enumerate(reader.pages, start=1)
        ]
    elif ext == ".docx":
        docs = [Document(page_content=docx2txt.process(str(path)) or "")]
    else:  # .txt / .md (section metadata for .md is added during chunking)
        docs = [Document(page_content=path.read_text(encoding="utf-8", errors="replace"))]

    digest = file_hash(path)
    cleaned: list[Document] = []
    for d in docs:
        if not d.page_content.strip():
            continue
        meta = {k: v for k, v in d.metadata.items() if k in {"page"}}
        meta.update(source=path.name, doc_hash=digest, file_type=ext.lstrip("."))
        cleaned.append(Document(page_content=d.page_content, metadata=meta))
    return cleaned
