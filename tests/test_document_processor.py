"""Tests for the page-aware document processing lifecycle."""
import asyncio
import json
import time
from pathlib import Path

import fitz
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import NullPool
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.routes import documents as document_routes
from app.api.routes import extraction as extraction_routes
from app.config import settings
from app.database.models import Base, Document
from app.dependencies import get_db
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
        time.sleep(0.1)
        return self.pages

    def extract_metadata(self, file_path):
        return {"title": "fixture"}


@pytest.fixture
def session_factory(tmp_path):
    database_path = tmp_path / "documents.sqlite"
    engine = create_async_engine(f"sqlite+aiosqlite:///{database_path}", poolclass=NullPool)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def create_tables():
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    asyncio.run(create_tables())
    yield factory
    asyncio.run(engine.dispose())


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


def add_document(factory, file_path: Path, status="uploaded") -> int:
    async def create():
        async with factory() as session:
            document = Document(
                filename="source.pdf",
                file_path=str(file_path.resolve()),
                file_size=file_path.stat().st_size if file_path.exists() else 0,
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


def run_processor(factory, processor, document_id):
    async def run():
        async with factory() as session:
            return await processor.process_document(session, document_id)

    return asyncio.run(run())


def test_process_single_page_pdf_persists_text_and_status(tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = make_pdf(upload_dir / "single.pdf", ["A page with enough readable text for native extraction."])
    document_id = add_document(session_factory, source)

    result = run_processor(
        session_factory,
        DocumentProcessor(upload_dir=upload_dir, table_extractor=StubTables()),
        document_id,
    )

    assert result.status == "completed"
    assert result.page_count == 1
    assert "[Page 1]" in result.processed_text
    assert result.metadata_json["pages"][0]["document_id"] == document_id
    assert result.metadata_json["pages"][0]["extraction_method"] == "pymupdf"
    text_blocks = result.metadata_json["pages"][0]["text_blocks"]
    assert text_blocks and text_blocks[0]["text"].strip().startswith("A page with enough")
    assert len(text_blocks[0]["bbox"]) == 4


def test_process_multi_page_pdf_preserves_page_and_table_association(tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = make_pdf(upload_dir / "multi.pdf", ["First page has enough text to avoid OCR.", "Second page also has enough text to avoid OCR."])
    document_id = add_document(session_factory, source)
    tables = StubTables([{"page": 2, "table_index": 0, "headers": ["A"], "rows": [["B"]]}])

    result = run_processor(
        session_factory,
        DocumentProcessor(upload_dir=upload_dir, table_extractor=tables),
        document_id,
    )

    pages = result.metadata_json["pages"]
    assert [page["page_number"] for page in pages] == [1, 2]
    assert pages[0]["tables"] == []
    assert pages[1]["tables"][0]["rows"] == [["B"]]
    assert "Page 2" in pages[1]["table_text"]
    assert "[Page 2]" in result.processed_text
    assert "[['B']]" in result.processed_text


def test_ocr_fallback_updates_text_and_records_method(tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = make_pdf(upload_dir / "scanned.pdf", [""])
    document_id = add_document(session_factory, source)
    ocr = StubOCR(text="Recognized page content from OCR.")
    processor = DocumentProcessor(
        upload_dir=upload_dir,
        table_extractor=StubTables(),
        ocr_processor=ocr,
    )

    result = run_processor(session_factory, processor, document_id)

    assert ocr.pages == [0]
    assert result.metadata_json["pages"][0]["text"] == "Recognized page content from OCR."
    assert result.metadata_json["pages"][0]["extraction_method"] == "tesseract"


@pytest.mark.parametrize("kind", ["blank_page", "corrupt"])
def test_empty_or_corrupt_pdf_is_marked_failed(kind, tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = upload_dir / f"{kind}.pdf"
    if kind == "blank_page":
        make_pdf(source, [""])
    else:
        source.write_bytes(b"not a pdf")
    document_id = add_document(session_factory, source)

    processor = DocumentProcessor(
        upload_dir=upload_dir,
        table_extractor=StubTables(),
        ocr_processor=StubOCR(text=""),
    )
    result = run_processor(
        session_factory,
        processor,
        document_id,
    )

    assert result.status == "failed"
    assert result.processing_error
    assert result.progress == 0.0


def test_missing_source_marks_document_failed(tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    missing = upload_dir / "missing.pdf"
    document_id = add_document(session_factory, missing)

    result = run_processor(
        session_factory,
        DocumentProcessor(upload_dir=upload_dir),
        document_id,
    )

    assert result.status == "failed"
    assert result.processing_error == "Stored PDF source file is missing."
    assert load_document(session_factory, document_id).status == "failed"


def test_ocr_failure_persists_page_error_and_failed_status(tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = make_pdf(upload_dir / "ocr-failure.pdf", [""])
    document_id = add_document(session_factory, source)
    processor = DocumentProcessor(
        upload_dir=upload_dir,
        table_extractor=StubTables(),
        ocr_processor=StubOCR(fail=True),
    )

    result = run_processor(session_factory, processor, document_id)

    assert result.status == "failed"
    assert "OCR failed" in result.processing_error
    assert result.metadata_json["pages"][0]["processing_errors"]
    assert result.page_count == 1


def test_reprocessing_completed_document_is_idempotent(tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = make_pdf(upload_dir / "once.pdf", ["Enough content to avoid using the OCR fallback."])
    document_id = add_document(session_factory, source)
    parser = DelayedParser({1: "Enough content to avoid using the OCR fallback."})
    processor = DocumentProcessor(
        upload_dir=upload_dir,
        pdf_parser=parser,
        table_extractor=StubTables(),
        ocr_processor=StubOCR(),
    )

    run_processor(session_factory, processor, document_id)
    second = run_processor(session_factory, processor, document_id)

    assert second.status == "completed"
    assert parser.calls == 1


def test_concurrent_processing_claims_document_once(tmp_path, session_factory):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    source = make_pdf(upload_dir / "concurrent.pdf", ["Enough content to avoid using the OCR fallback."])
    document_id = add_document(session_factory, source)
    parser = DelayedParser({1: "Enough content to avoid using the OCR fallback."})
    processor = DocumentProcessor(
        upload_dir=upload_dir,
        pdf_parser=parser,
        table_extractor=StubTables(),
        ocr_processor=StubOCR(),
    )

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


def test_upload_processing_then_extraction_integration(tmp_path, session_factory, monkeypatch):
    upload_dir = tmp_path / "api-uploads"
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        document_routes,
        "document_processor",
        DocumentProcessor(upload_dir=upload_dir, table_extractor=StubTables()),
    )

    class MockGroq:
        async def complete_json(self, prompt, system_prompt=""):
            assert "Integration test paper" in prompt
            return json.dumps({"title": "Integration test paper"})

    async def override_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app = FastAPI()
    monkeypatch.setattr(extraction_routes, "get_groq_client", lambda: MockGroq())
    app.include_router(document_routes.router, prefix="/api/documents")
    app.include_router(extraction_routes.router, prefix="/api/extraction")
    app.dependency_overrides[get_db] = override_db
    pdf_bytes_path = make_pdf(tmp_path / "integration.pdf", ["Integration test paper has enough source text for parsing."])
    pdf_bytes = pdf_bytes_path.read_bytes()

    with TestClient(app) as client:
        uploaded = client.post(
            "/api/documents/upload",
            files={"file": ("integration.pdf", pdf_bytes, "application/pdf")},
        )
        assert uploaded.status_code == 200
        document = uploaded.json()
        assert document["status"] == "completed"
        assert document["page_count"] == 1

        extracted = client.post(
            f"/api/extraction/{document['id']}/extract",
            json={"schema_type": "default"},
        )
        assert extracted.status_code == 200
        assert extracted.json()["extracted_data"]["title"] == "Integration test paper"

        status = client.get(f"/api/documents/{document['id']}/status")
        assert status.status_code == 200
        assert status.json()["status"] == "completed"


def test_document_processor_rejects_unknown_document(tmp_path, session_factory):
    processor = DocumentProcessor(upload_dir=tmp_path)
    with pytest.raises(DocumentNotFoundError):
        run_processor(session_factory, processor, 999)

