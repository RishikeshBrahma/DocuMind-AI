"""Tests for the page-aware document processing lifecycle (Postgres + Storage)."""
import asyncio
from pathlib import Path

import fitz
import pytest

from app.database.models import Document
from app.services import storage
from app.services.document_processor import (
    DocumentNotFoundError,
    DocumentProcessor,
)
from app.ingestion.pdf_parser import PDFParser


class StubTables:
    def __init__(self, tables=None):
        self.tables = tables or []

    def extract_tables(self, file_path):
        return self.tables

    def tables_to_markdown(self, tables):
        return "\n".join(
            f"Page {table['page']}: {table['headers']} {table['rows']}"
            for table in tables
        )


class StubOCR:
    def __init__(self, text="OCR extracted text", fail=False):
        self.text = text
        self.fail = fail
        self.pages = []

    def needs_ocr(self, text):
        return len(text.strip()) < 50

    def ocr_page(self, pdf_path, page_num):
        self.pages.append(page_num)
        if self.fail:
            raise RuntimeError("Tesseract unavailable")
        return self.text


class DelayedParser:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0

    def extract_text(self, file_path):
        self.calls += 1
        return self.pages

    def extract_metadata(self, file_path):
        return {"title": "fixture"}


@pytest.fixture(autouse=True)
def no_vector_indexing(monkeypatch):
    """Keep processing tests about parsing/persistence, not embedding."""
    async def _noop(self, document):
        return 0
    monkeypatch.setattr("app.rag.indexer.DocumentIndexer.index_document", _noop)


def make_pdf(path: Path, page_texts: list[str]) -> Path:
    pdf = fitz.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()
    return path


def test_pymupdf_geometry_contains_real_page_text_boxes(tmp_path):
    pdf_path = make_pdf(tmp_path / "geometry.pdf", ["Unique citation geometry phrase."])
    geometry = PDFParser().extract_text_geometry(str(pdf_path))
    assert len(geometry[1]) == 1
    block = geometry[1][0]
    assert block["text"].strip() == "Unique citation geometry phrase."
    assert len(block["bbox"]) == 4
    assert block["bbox"][0] >= 0 and block["bbox"][2] > block["bbox"][0]


def add_document(factory, tenant, file_path: Path, status="queued") -> str:
    async def create():
        async with factory() as session:
            document = Document(
                filename="source.pdf",
                workspace_id=tenant["workspace_id"],
                owner_id=tenant["user_id"],
                storage_path=str(file_path.resolve()) if file_path.exists() else None,
                size_bytes=file_path.stat().st_size if file_path.exists() else 0,
                status=status,
            )
            session.add(document)
            await session.commit()
            return document.id

    return asyncio.run(create())


def load_document(factory, document_id):
    async def load():
        async with factory() as session:
            return await session.get(Document, document_id)
    return asyncio.run(load())


def run_processor(factory, processor, document_id, monkeypatch, source_exists=True):
    # Resolve the stored object path back to the local fixture PDF.
    def _download(storage_path):
        if not source_exists or not Path(storage_path).exists():
            raise storage.StorageError("Stored PDF source file is missing.")
        return Path(storage_path)
    monkeypatch.setattr(storage, "download_to_temp", _download)

    async def run():
        async with factory() as session:
            return await processor.process_document(session, document_id)
    return asyncio.run(run())


def test_process_single_page_pdf_persists_text_and_status(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    source = make_pdf(Path(tenant["workspace_id"] + "_single.pdf"), ["A page with enough readable text for native extraction."])
    document_id = add_document(session_factory, tenant, source)

    result = run_processor(
        session_factory, DocumentProcessor(table_extractor=StubTables()),
        document_id, monkeypatch,
    )

    assert result.status == "completed"
    assert result.page_count == 1
    pages = result.doc_metadata["pages"]
    assert pages[0]["document_id"] == document_id
    assert pages[0]["extraction_method"] == "pymupdf"
    text_blocks = pages[0]["text_blocks"]
    assert text_blocks and text_blocks[0]["text"].strip().startswith("A page with enough")
    assert len(text_blocks[0]["bbox"]) == 4


def test_process_multi_page_pdf_preserves_page_and_table_association(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    source = make_pdf(Path("multi.pdf"), ["First page has enough text to avoid OCR.", "Second page also has enough text to avoid OCR."])
    document_id = add_document(session_factory, tenant, source)
    tables = StubTables([{"page": 2, "table_index": 0, "headers": ["A"], "rows": [["B"]]}])

    result = run_processor(
        session_factory, DocumentProcessor(table_extractor=tables),
        document_id, monkeypatch,
    )

    pages = result.doc_metadata["pages"]
    assert [page["page_number"] for page in pages] == [1, 2]
    assert pages[0]["tables"] == []
    assert pages[1]["tables"][0]["rows"] == [["B"]]
    assert "Page 2" in pages[1]["table_text"]


def test_ocr_fallback_updates_text_and_records_method(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    source = make_pdf(Path("scanned.pdf"), [""])
    document_id = add_document(session_factory, tenant, source)
    ocr = StubOCR(text="Recognized page content from OCR.")
    processor = DocumentProcessor(table_extractor=StubTables(), ocr_processor=ocr)

    result = run_processor(session_factory, processor, document_id, monkeypatch)

    assert ocr.pages == [0]
    assert result.doc_metadata["pages"][0]["text"] == "Recognized page content from OCR."
    assert result.doc_metadata["pages"][0]["extraction_method"] == "tesseract"


@pytest.mark.parametrize("kind", ["blank_page", "corrupt"])
def test_empty_or_corrupt_pdf_is_marked_failed(kind, session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    source = Path(f"{kind}.pdf")
    if kind == "blank_page":
        make_pdf(source, [""])
    else:
        source.write_bytes(b"not a pdf")
    document_id = add_document(session_factory, tenant, source)

    processor = DocumentProcessor(table_extractor=StubTables(), ocr_processor=StubOCR(text=""))
    result = run_processor(session_factory, processor, document_id, monkeypatch)

    assert result.status == "failed"
    assert result.processing_error
    assert result.progress == 0.0


def test_missing_source_marks_document_failed(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    document_id = add_document(session_factory, tenant, Path("missing.pdf"), status="queued")
    # storage_path stays NULL because the file does not exist.

    result = run_processor(
        session_factory, DocumentProcessor(), document_id, monkeypatch, source_exists=False,
    )

    assert result.status == "failed"
    assert "missing" in (result.processing_error or "").lower()
    assert load_document(session_factory, document_id).status == "failed"


def test_ocr_failure_persists_page_error_and_failed_status(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    source = make_pdf(Path("ocr-failure.pdf"), [""])
    document_id = add_document(session_factory, tenant, source)
    processor = DocumentProcessor(table_extractor=StubTables(), ocr_processor=StubOCR(fail=True))

    result = run_processor(session_factory, processor, document_id, monkeypatch)

    assert result.status == "failed"
    assert "OCR failed" in result.processing_error
    assert result.doc_metadata["pages"][0]["processing_errors"]
    assert result.page_count == 1


def test_reprocessing_completed_document_is_idempotent(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    source = make_pdf(Path("once.pdf"), ["Enough content to avoid using the OCR fallback."])
    document_id = add_document(session_factory, tenant, source)
    parser = DelayedParser({1: "Enough content to avoid using the OCR fallback."})
    processor = DocumentProcessor(pdf_parser=parser, table_extractor=StubTables(), ocr_processor=StubOCR())

    run_processor(session_factory, processor, document_id, monkeypatch)
    second = run_processor(session_factory, processor, document_id, monkeypatch)

    assert second.status == "completed"
    assert parser.calls == 1


def test_concurrent_processing_claims_document_once(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    source = make_pdf(Path("concurrent.pdf"), ["Enough content to avoid using the OCR fallback."])
    document_id = add_document(session_factory, tenant, source)
    parser = DelayedParser({1: "Enough content to avoid using the OCR fallback."})
    processor = DocumentProcessor(pdf_parser=parser, table_extractor=StubTables(), ocr_processor=StubOCR())

    def _download(storage_path):
        return Path(storage_path)
    monkeypatch.setattr(storage, "download_to_temp", _download)

    async def process_concurrently():
        async with session_factory() as first, session_factory() as second:
            return await asyncio.gather(
                processor.process_document(first, document_id),
                processor.process_document(second, document_id),
            )

    results = asyncio.run(process_concurrently())

    assert parser.calls == 1
    assert load_document(session_factory, document_id).status == "completed"
    assert all(result.status in {"processing", "completed"} for result in results)


def test_document_processor_rejects_unknown_document(session_factory, make_tenant, monkeypatch):
    processor = DocumentProcessor()
    with pytest.raises(DocumentNotFoundError):
        run_processor(session_factory, processor, "00000000-0000-0000-0000-000000000000", monkeypatch)
