"""Split Documents into chunks with stable, content-hashed chunk ids."""

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

_MD_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def make_chunk_id(source: str, location: str, text: str) -> str:
    return hashlib.sha256(f"{source}|{location}|{text}".encode("utf-8")).hexdigest()[:16]


def _split_markdown(doc: Document) -> list[Document]:
    sections = MarkdownHeaderTextSplitter(_MD_HEADERS, strip_headers=False).split_text(doc.page_content)
    out: list[Document] = []
    for s in sections:
        headers = [s.metadata[k] for _, k in _MD_HEADERS if k in s.metadata]
        meta = dict(doc.metadata)
        if headers:
            meta["section"] = " > ".join(headers)
        out.append(Document(page_content=s.page_content, metadata=meta))
    return out


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    pre: list[Document] = []
    for d in docs:
        pre.extend(_split_markdown(d) if d.metadata.get("file_type") == "md" else [d])

    chunks = splitter.split_documents(pre)
    counters: dict[str, int] = {}
    seen: set[str] = set()
    result: list[Document] = []
    for c in chunks:
        source = c.metadata["source"]
        location = str(c.metadata.get("page") or c.metadata.get("section") or "")
        chunk_id = make_chunk_id(source, location, c.page_content)
        if chunk_id in seen:  # identical text at the same location: keep one
            continue
        seen.add(chunk_id)
        c.metadata["chunk_id"] = chunk_id
        c.metadata["chunk_index"] = counters.get(source, 0)
        counters[source] = c.metadata["chunk_index"] + 1
        result.append(c)
    return result
