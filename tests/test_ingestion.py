from pathlib import Path

import pytest

from rag_qa.ingestion.chunking import split_documents
from rag_qa.ingestion.loaders import UnsupportedFileType, load_file
from rag_qa.ingestion.pipeline import ingest_files


def test_load_md_sets_source_and_hash(sample_md: Path) -> None:
    docs = load_file(sample_md)
    assert docs and all(d.metadata["source"] == "guide.md" for d in docs)
    assert len(docs[0].metadata["doc_hash"]) == 64


def test_unsupported_extension(tmp_path: Path) -> None:
    p = tmp_path / "x.csv"
    p.write_text("a,b")
    with pytest.raises(UnsupportedFileType):
        load_file(p)


def test_md_chunks_carry_section_and_chunk_id(sample_md: Path) -> None:
    chunks = split_documents(load_file(sample_md), chunk_size=300, chunk_overlap=30)
    sections = {c.metadata.get("section") for c in chunks}
    assert "Guide > Setup" in sections and "Guide > Usage" in sections
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_ids_are_stable(sample_txt: Path) -> None:
    a = split_documents(load_file(sample_txt), 200, 20)
    b = split_documents(load_file(sample_txt), 200, 20)
    assert [c.metadata["chunk_id"] for c in a] == [c.metadata["chunk_id"] for c in b]


def test_reingest_is_idempotent(sample_md: Path, sample_txt: Path, store, settings) -> None:
    first = ingest_files([sample_md, sample_txt], store, settings)
    assert {f.status for f in first.files} == {"ingested"}
    count = store.count()

    second = ingest_files([sample_md, sample_txt], store, settings)
    assert {f.status for f in second.files} == {"skipped"}
    assert store.count() == count


def test_changed_file_replaces_old_chunks(sample_md: Path, store, settings) -> None:
    ingest_files([sample_md], store, settings)
    sample_md.write_text("# Guide\n\nCompletely new content.\n", encoding="utf-8")
    report = ingest_files([sample_md], store, settings)
    assert report.files[0].status == "updated"
    docs = store.list_documents()
    assert len(docs) == 1 and docs[0].chunks == report.files[0].chunks


def _write_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal valid PDF with one line of text per page (no extra deps)."""
    n = len(pages)
    page_ids = [3 + 2 * i for i in range(n)]
    font_id = 3 + 2 * n
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {n} >>".encode(),
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {page_ids[i] + 1} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(out))


def _write_docx(path: Path, paragraphs: list[str]) -> None:
    """Write a minimal .docx (a zip with word/document.xml)."""
    import zipfile

    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        z.writestr("word/document.xml", f'<?xml version="1.0"?><w:document xmlns:w="{ns}"><w:body>{body}</w:body></w:document>')


def test_load_pdf_one_doc_per_page_1_indexed(tmp_path: Path) -> None:
    pdf = tmp_path / "manual.pdf"
    _write_pdf(pdf, ["First page text", "Second page text"])
    docs = load_file(pdf)
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "First page" in docs[0].page_content and "Second page" in docs[1].page_content
    assert all(d.metadata["source"] == "manual.pdf" and d.metadata["file_type"] == "pdf" for d in docs)


def test_load_docx_single_doc_no_page(tmp_path: Path) -> None:
    docx = tmp_path / "policy.docx"
    _write_docx(docx, ["Leave policy", "Twenty days per year"])
    docs = load_file(docx)
    assert len(docs) == 1 and "page" not in docs[0].metadata
    assert "Leave policy" in docs[0].page_content and "Twenty days" in docs[0].page_content
    assert docs[0].metadata["file_type"] == "docx"


def test_bad_file_reports_error(tmp_path: Path, store, settings) -> None:
    bad = tmp_path / "bad.xyz"
    bad.write_text("nope")
    report = ingest_files([bad], store, settings)
    assert report.files[0].status == "error"
