"""Document upload and status endpoints."""
from pathlib import Path
import json
import time
from uuid import uuid4

from fastapi import APIRouter, File, UploadFile, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.api.schemas.document import (
    DocumentResponse,
    DocumentListResponse,
    DocumentStatusResponse,
)
from app.database.repositories import DocumentRepository
from app.config import settings
from app.services.document_processor import document_processor
from app.observability import get_request_id

router = APIRouter()


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Store and synchronously process a PDF without invoking the LLM."""
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    content = await file.read()
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    save_path = settings.UPLOAD_DIR / f"{uuid4().hex}.pdf"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(content)

    repo = DocumentRepository(db)
    persistence_started = time.perf_counter()
    try:
        document = await repo.create_document(
            filename=filename,
            file_path=str(save_path.resolve()),
            file_size=len(content),
        )
    except Exception:
        save_path.unlink(missing_ok=True)
        raise
    logger.info(json.dumps({
        "event": "document_stage", "document_id": document.id,
        "stage": "database_record_creation",
        "request_id": get_request_id(),
        "latency_ms": round((time.perf_counter() - persistence_started) * 1000, 2),
    }, sort_keys=True, separators=(",", ":")))

    document = await document_processor.process_document(db, document.id)
    logger.info("Document uploaded and processed: {}", document.id)
    return document


@router.get("/", response_model=DocumentListResponse)
async def list_documents(db: AsyncSession = Depends(get_db)):
    """List all uploaded documents."""
    repo = DocumentRepository(db)
    documents = await repo.list_documents()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get document details by ID."""
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get the processing status of a document."""
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DocumentStatusResponse(
        document_id=document_id,
        status=document.status,
        progress=document.progress,
        processing_error=document.processing_error,
    )


@router.delete("/{document_id}")
async def delete_document(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Delete a document and its associated data."""
    repo = DocumentRepository(db)
    success = await repo.delete_document(document_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"message": "Document deleted successfully."}
