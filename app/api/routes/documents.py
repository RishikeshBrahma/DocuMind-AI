"""Document upload and status endpoints."""
from pathlib import Path
import json
import time

from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, Header
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.core.security import CurrentUser, get_current_user
from app.api.access import resolve_scope
from app.api.schemas.document import (
    DocumentResponse,
    DocumentListResponse,
    DocumentStatusResponse,
)
from app.database.repositories import DocumentRepository, WorkspaceRepository
from app.services import storage
from app.services.document_processor import document_processor
from app.observability import get_request_id

router = APIRouter()


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
    x_workspace_id: str | None = Header(default=None, alias="X-Workspace-Id"),
):
    """Store and synchronously process a PDF without invoking the LLM."""
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    content = await file.read()
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    # Resolve the destination workspace from Postgres membership (never a trusted
    # header). A spoofed X-Workspace-Id the caller is not a member of is ignored
    # in favour of their personal workspace, so data can never be filed elsewhere.
    ws_repo = WorkspaceRepository(db)
    membership = await ws_repo.get_user_workspace_ids(user.id)
    workspace_id = x_workspace_id if (x_workspace_id and x_workspace_id in membership) else None
    if workspace_id is None:
        workspace_id = await ws_repo.get_personal_workspace_id(user.id)
    if workspace_id is None:
        raise HTTPException(
            status_code=503,
            detail="No workspace is available for this account; contact support.",
        )

    repo = DocumentRepository(db)
    persistence_started = time.perf_counter()
    document = await repo.create_document(
        filename=filename,
        workspace_id=workspace_id,
        owner_id=user.id,
        size_bytes=len(content),
        mime_type="application/pdf",
    )
    await db.commit()
    logger.info(json.dumps({
        "event": "document_stage", "document_id": document.id,
        "stage": "database_record_creation",
        "request_id": get_request_id(),
        "latency_ms": round((time.perf_counter() - persistence_started) * 1000, 2),
    }, sort_keys=True, separators=(",", ":")))

    try:
        storage_path = storage.upload_pdf(workspace_id, document.id, filename, content)
    except storage.StorageError as exc:
        await repo.delete_document(document.id, owner_id=user.id)
        await db.commit()
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    await repo.set_storage_path(document.id, storage_path)
    await db.commit()
    await db.refresh(document)

    try:
        document = await document_processor.process_document(db, document.id)
    except Exception:
        storage.delete_object(storage_path)
        raise
    logger.info("Document uploaded and processed: {}", document.id)
    return document


@router.get("/", response_model=DocumentListResponse)
async def list_documents(
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """List only the documents owned by, or shared within the caller's workspaces."""
    scope = await resolve_scope(db, user)
    repo = DocumentRepository(db)
    documents = await repo.list_documents(owner_id=scope.owner_id, workspace_ids=scope.workspace_ids)
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Get document details by ID, scoped to the caller's access (own + workspaces)."""
    scope = await resolve_scope(db, user)
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id, owner_id=scope.owner_id, workspace_ids=scope.workspace_ids)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Get the processing status of a document in the caller's access scope."""
    scope = await resolve_scope(db, user)
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id, owner_id=scope.owner_id, workspace_ids=scope.workspace_ids)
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
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Delete a document the caller owns, its stored object, and its data."""
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id, owner_id=user.id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    storage.delete_object(document.storage_path)
    success = await repo.delete_document(document_id, owner_id=user.id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found.")
    await db.commit()
    return {"message": "Document deleted successfully."}
