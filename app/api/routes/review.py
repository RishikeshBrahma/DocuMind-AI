"""Human review endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.api.access import require_accessible_document
from app.review.review_service import ReviewService

router = APIRouter()


@router.get("/{document_id}")
async def get_review_data(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    document=Depends(require_accessible_document),
):
    """Get extracted data ready for review (own + shared-workspace documents)."""
    service = ReviewService(db)
    review_data = await service.get_review_data(document.id)
    if not review_data:
        raise HTTPException(status_code=404, detail="No data available for review.")
    return review_data


@router.post("/{document_id}/approve")
async def approve_extraction(
    document_id: str,
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
    document=Depends(require_accessible_document),
):
    """Approve extracted data on an accessible document."""
    service = ReviewService(db)
    result = await service.approve(document.id, reviewer=reviewer)
    logger.info(f"Document {document.id} approved by {reviewer}")
    return result


@router.post("/{document_id}/reject")
async def reject_extraction(
    document_id: str,
    reason: str = "",
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
    document=Depends(require_accessible_document),
):
    """Reject extracted data on an accessible document with a reason."""
    service = ReviewService(db)
    result = await service.reject(document.id, reason=reason, reviewer=reviewer)
    logger.info(f"Document {document.id} rejected by {reviewer}: {reason}")
    return result


@router.put("/{document_id}/edit")
async def edit_extraction(
    document_id: str,
    edits: dict,
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
    document=Depends(require_accessible_document),
):
    """Edit extracted data on an accessible document."""
    service = ReviewService(db)
    result = await service.edit(document.id, edits=edits, reviewer=reviewer)
    logger.info(f"Document {document.id} edited by {reviewer}")
    return result


@router.get("/{document_id}/audit")
async def get_audit_trail(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    document=Depends(require_accessible_document),
):
    """Get the audit trail for an accessible document."""
    service = ReviewService(db)
    trail = await service.get_audit_trail(document.id)
    return {"document_id": document.id, "audit_trail": trail}
