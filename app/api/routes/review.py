"""Human review endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.review.review_service import ReviewService

router = APIRouter()


@router.get("/{document_id}")
async def get_review_data(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get extracted data ready for human review."""
    service = ReviewService(db)
    review_data = await service.get_review_data(document_id)
    if not review_data:
        raise HTTPException(status_code=404, detail="No data available for review.")
    return review_data


@router.post("/{document_id}/approve")
async def approve_extraction(
    document_id: int,
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
):
    """Approve extracted data."""
    service = ReviewService(db)
    result = await service.approve(document_id, reviewer=reviewer)
    logger.info(f"Document {document_id} approved by {reviewer}")
    return result


@router.post("/{document_id}/reject")
async def reject_extraction(
    document_id: int,
    reason: str = "",
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
):
    """Reject extracted data with a reason."""
    service = ReviewService(db)
    result = await service.reject(document_id, reason=reason, reviewer=reviewer)
    logger.info(f"Document {document_id} rejected by {reviewer}: {reason}")
    return result


@router.put("/{document_id}/edit")
async def edit_extraction(
    document_id: int,
    edits: dict,
    reviewer: str = "anonymous",
    db: AsyncSession = Depends(get_db),
):
    """Edit extracted data manually."""
    service = ReviewService(db)
    result = await service.edit(document_id, edits=edits, reviewer=reviewer)
    logger.info(f"Document {document_id} edited by {reviewer}")
    return result


@router.get("/{document_id}/audit")
async def get_audit_trail(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get the audit trail for a document."""
    service = ReviewService(db)
    trail = await service.get_audit_trail(document_id)
    return {"document_id": document_id, "audit_trail": trail}
