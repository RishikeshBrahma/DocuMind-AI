"""Document upload and status endpoints."""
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

router = APIRouter()


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Upload a PDF document for processing."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    content = await file.read()
    save_path = settings.UPLOAD_DIR / file.filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(content)

    repo = DocumentRepository(db)
    document = await repo.create_document(
        filename=file.filename,
        file_path=str(save_path),
        file_size=len(content),
    )
    logger.info(f"Document uploaded: {file.filename}")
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
