"""Page-aware PDF processing, persistence, and lifecycle status handling."""
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database.repositories import DocumentRepository
from app.observability import get_request_id
from app.ingestion.normalizer import TextNormalizer
from app.ingestion.ocr import OCRProcessor
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.table_extractor import TableExtractor


class DocumentNotFoundError(LookupError):
    """Raised when processing references a missing document record."""


class DocumentProcessingError(RuntimeError):
    """A processing failure whose status has been persisted."""


@dataclass
class ProcessingResult:
    pages: list[dict[str, Any]]
    processed_text: str
    page_count: int
    pdf_metadata: dict[str, Any]
    errors: list[str]


class DocumentProcessor:
    """Coordinate existing PDF, OCR, table, and normalization components."""

    def __init__(
        self,
        upload_dir: str | Path | None = None,
        pdf_parser: PDFParser | None = None,
        table_extractor: TableExtractor | None = None,
        ocr_processor: OCRProcessor | None = None,
        normalizer: TextNormalizer | None = None,
    ):
        self.upload_dir = Path(upload_dir or settings.UPLOAD_DIR).resolve()
        self.pdf_parser = pdf_parser or PDFParser()
        self.table_extractor = table_extractor or TableExtractor()
        self.ocr_processor = ocr_processor or OCRProcessor()
        self.normalizer = normalizer or TextNormalizer()

    async def process_document(
        self, db: AsyncSession, document_id: str
    ):
        """Process one stored PDF, returning its document record when successful.

        A database compare-and-set prevents simultaneous workers from starting
        the same document. Completed documents are idempotently returned; failed
        documents may be retried.
        """
        repository = DocumentRepository(db)
        document = await repository.get_document(document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document {document_id} was not found.")

        claimed = await repository.claim_processing(document_id)
        await db.commit()
        await db.refresh(document)
        if not claimed:
            # Another request owns processing, or this document is already done.
            return document

        temp_path: Path | None = None
        try:
            from app.services import storage
            temp_path = storage.download_to_temp(document.storage_path)
            result = await asyncio.to_thread(self._process_pdf, temp_path, document_id)
        except DocumentProcessingError as exc:
            await db.rollback()
            document = await repository.get_document(document_id)
            if document is not None:
                await repository.save_processing_result(
                    document, pages=[], page_count=0, pdf_metadata={},
                    errors=[str(exc)],
                )
                await db.commit()
            logger.warning("Document processing failed for document {}: {}", document_id, exc)
            return document
        except Exception:
            # Keep programming/database errors visible while ensuring the
            # lifecycle does not remain stuck in processing after a handled error.
            await db.rollback()
            document = await repository.get_document(document_id)
            if document is not None:
                await repository.save_processing_result(
                    document, pages=[], page_count=0, pdf_metadata={},
                    errors=["Unexpected processing error; inspect server logs."],
                )
                await db.commit()
            logger.exception("Unexpected document processing error for document {}", document_id)
            raise
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        document = await repository.get_document(document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document {document_id} was deleted during processing.")
        await repository.save_processing_result(
            document,
            pages=result.pages,
            page_count=result.page_count,
            pdf_metadata=result.pdf_metadata,
            errors=result.errors,
        )
        persist_started = time.perf_counter()
        await db.commit()
        logger.info(json.dumps({
            "event": "document_stage", "document_id": document_id,
            "stage": "database_persistence",
            "request_id": get_request_id(),
            "latency_ms": round((time.perf_counter() - persist_started) * 1000, 2),
            "page_count": result.page_count,
        }, sort_keys=True, separators=(",", ":")))
        if result.errors:
            logger.warning("Document {} processing completed with errors", document_id)
            return document

        # Embed the freshly stored pages into the pgvector chunk store so the
        # document is immediately answerable without a lazy index build.
        index_started = time.perf_counter()
        try:
            from app.rag.indexer import DocumentIndexer
            from app.dependencies import get_vector_store
            chunk_count = await DocumentIndexer(get_vector_store()).index_document(document)
            logger.info(json.dumps({
                "event": "document_stage", "document_id": document_id,
                "stage": "vector_indexing", "request_id": get_request_id(),
                "latency_ms": round((time.perf_counter() - index_started) * 1000, 2),
                "chunk_count": chunk_count,
            }, sort_keys=True, separators=(",", ":")))
        except Exception as exc:
            # Retrieval is served from Postgres; an embedding failure degrades to
            # the admin-driven /index rebuild rather than failing the upload.
            logger.warning("Vector indexing failed for document {} ({}).", document_id, type(exc).__name__)

        logger.info("Document {} processing completed ({} pages)", document_id, result.page_count)
        return document

    def _process_pdf(self, source_path: Path, document_id: str) -> ProcessingResult:
        total_started = time.perf_counter()
        stage_started = total_started
        try:
            raw_pages = self.pdf_parser.extract_text(str(source_path))
        except (fitz.FileDataError, RuntimeError, ValueError) as exc:
            raise DocumentProcessingError(
                f"PDF text extraction failed ({type(exc).__name__})."
            ) from exc
        try:
            page_geometry = self.pdf_parser.extract_text_geometry(str(source_path))
        except Exception as exc:
            # Geometry is optional. Keep the PDF usable and show the cited text
            # separately whenever exact source coordinates cannot be recovered.
            logger.info("PDF text geometry unavailable for document {} ({})", document_id, type(exc).__name__)
            page_geometry = {}
        logger.info(json.dumps({
            "event": "document_stage", "document_id": document_id,
            "stage": "pdf_text_extraction", "request_id": get_request_id(),
            "latency_ms": round((time.perf_counter() - stage_started) * 1000, 2),
            "page_count": len(raw_pages),
        }, sort_keys=True, separators=(",", ":")))

        if not raw_pages:
            raise DocumentProcessingError("PDF contains no readable pages.")

        errors: list[str] = []
        extraction_methods = {page_number: "pymupdf" for page_number in raw_pages}
        page_errors: dict[int, list[str]] = {page_number: [] for page_number in raw_pages}

        stage_started = time.perf_counter()
        ocr_page_count = 0
        for page_number, text in raw_pages.items():
            if not self.ocr_processor.needs_ocr(text):
                continue
            try:
                ocr_text = self.ocr_processor.ocr_page(str(source_path), page_number - 1)
                ocr_page_count += 1
                if ocr_text.strip():
                    raw_pages[page_number] = ocr_text
                    extraction_methods[page_number] = "tesseract"
                else:
                    error = f"Page {page_number}: OCR returned no text."
                    page_errors[page_number].append(error)
                    errors.append(error)
                    extraction_methods[page_number] = "tesseract_empty"
            except Exception as exc:
                error = f"Page {page_number}: OCR failed ({type(exc).__name__})."
                page_errors[page_number].append(error)
                errors.append(error)

        logger.info(json.dumps({
            "event": "document_stage", "document_id": document_id,
            "stage": "ocr_fallback", "request_id": get_request_id(),
            "latency_ms": round((time.perf_counter() - stage_started) * 1000, 2),
            "pages_processed": ocr_page_count,
        }, sort_keys=True, separators=(",", ":")))

        stage_started = time.perf_counter()
        try:
            tables = self.table_extractor.extract_tables(str(source_path))
        except Exception as exc:
            # Preserve parsed text and its page references, but mark the record
            # failed because table extraction is a required processing stage.
            error = f"Table extraction failed ({type(exc).__name__})."
            errors.append(error)
            for page_errors_for_page in page_errors.values():
                page_errors_for_page.append(error)
            tables = []
        logger.info(json.dumps({
            "event": "document_stage", "document_id": document_id,
            "stage": "table_extraction", "request_id": get_request_id(),
            "latency_ms": round((time.perf_counter() - stage_started) * 1000, 2),
            "table_count": len(tables),
        }, sort_keys=True, separators=(",", ":")))

        stage_started = time.perf_counter()
        normalized_pages = self.normalizer.normalize_pages(raw_pages)
        tables_by_page: dict[int, list[dict]] = {
            page_number: [] for page_number in raw_pages
        }
        for table in tables:
            page_number = table.get("page")
            if page_number in tables_by_page:
                tables_by_page[page_number].append(table)
            else:
                errors.append(f"Table references unknown page {page_number}.")

        pages = []
        text_blocks = []
        for page_number in sorted(normalized_pages):
            page_text = normalized_pages[page_number]
            table_text = self.table_extractor.tables_to_markdown(
                tables_by_page[page_number]
            )
            page_record = {
                "document_id": document_id,
                "page_number": page_number,
                "text": page_text,
                "tables": tables_by_page[page_number],
                "table_text": table_text,
                "text_blocks": page_geometry.get(page_number, []),
                "extraction_method": extraction_methods[page_number],
                "processing_errors": page_errors[page_number],
            }
            pages.append(page_record)
            text_blocks.append(
                f"[Page {page_number}]\n{page_text}"
                + (f"\n\n{table_text}" if table_text else "")
            )

        try:
            pdf_metadata = self.pdf_parser.extract_metadata(str(source_path))
        except (fitz.FileDataError, RuntimeError, ValueError) as exc:
            pdf_metadata = {}
            error = f"PDF metadata extraction failed ({type(exc).__name__})."
            errors.append(error)
            for page_errors_for_page in page_errors.values():
                page_errors_for_page.append(error)

        if not pages:
            raise DocumentProcessingError("PDF contains no readable pages.")

        logger.info(json.dumps({
            "event": "document_stage", "document_id": document_id,
            "stage": "normalize_and_persist_payload", "request_id": get_request_id(),
            "latency_ms": round((time.perf_counter() - stage_started) * 1000, 2),
            "page_count": len(pages),
        }, sort_keys=True, separators=(",", ":")))
        logger.info(json.dumps({
            "event": "document_processing_complete", "document_id": document_id,
            "request_id": get_request_id(),
            "latency_ms": round((time.perf_counter() - total_started) * 1000, 2),
            "page_count": len(pages), "error_count": len(errors),
        }, sort_keys=True, separators=(",", ":")))

        return ProcessingResult(
            pages=pages,
            processed_text="\n\n".join(text_blocks),
            page_count=len(pages),
            pdf_metadata=pdf_metadata,
            errors=errors,
        )


document_processor = DocumentProcessor()
