"""Human review endpoints."""
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.review.review_service import ReviewService
from app.database.repositories import DocumentRepository
from app.access import require_document_access, require_document_edit
from app.database.models import AuditEvent
from app.observability import get_request_id

router = APIRouter()


@router.get("/{document_id}")
async def get_review_data(
    request: Request,
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get extracted data ready for human review."""
    document = await DocumentRepository(db).get_document(document_id)
    await require_document_access(db, document, request, action="read_review")
    service = ReviewService(db)
    review_data = await service.get_review_data(document_id)
    if not review_data:
        raise HTTPException(status_code=404, detail="No data available for review.")
    return review_data


@router.post("/{document_id}/approve")
async def approve_extraction(
    request: Request,
    document_id: int,
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
):
    """Approve extracted data."""
    document = await DocumentRepository(db).get_document(document_id)
    await require_document_edit(db, document, request, action="approve_extraction")
    reviewer = getattr(request.state, "user_email", reviewer)
    service = ReviewService(db)
    result = await service.approve(document_id, reviewer=reviewer)
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="extraction_approved", resource_type="document", resource_id=str(document_id), request_id=get_request_id()))
    logger.info(f"Document {document_id} approved by {reviewer}")
    return result


@router.post("/{document_id}/reject")
async def reject_extraction(
    request: Request,
    document_id: int,
    reason: str = "",
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
):
    """Reject extracted data with a reason."""
    document = await DocumentRepository(db).get_document(document_id)
    await require_document_edit(db, document, request, action="reject_extraction")
    reviewer = getattr(request.state, "user_email", reviewer)
    service = ReviewService(db)
    result = await service.reject(document_id, reason=reason, reviewer=reviewer)
    logger.info("Document review rejection recorded: document_id={} reviewer={}", document_id, reviewer)
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="extraction_rejected", resource_type="document", resource_id=str(document_id), request_id=get_request_id()))
    return result


@router.put("/{document_id}/edit")
async def edit_extraction(
    request: Request,
    document_id: int,
    edits: dict,
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
):
    """Edit extracted data manually."""
    document = await DocumentRepository(db).get_document(document_id)
    await require_document_edit(db, document, request, action="edit_extraction")
    reviewer = getattr(request.state, "user_email", reviewer)
    service = ReviewService(db)
    result = await service.edit(document_id, edits=edits, reviewer=reviewer)
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="extraction_edited", resource_type="document", resource_id=str(document_id), request_id=get_request_id(), metadata_json={"field_names": list(edits)[:100]}))
    logger.info(f"Document {document_id} edited by {reviewer}")
    return result


@router.get("/{document_id}/audit")
async def get_audit_trail(
    request: Request,
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get the audit trail for a document."""
    document = await DocumentRepository(db).get_document(document_id)
    await require_document_edit(db, document, request, action="read_document_audit")
    service = ReviewService(db)
    trail = await service.get_audit_trail(document_id)
    return {"document_id": document_id, "audit_trail": trail}
