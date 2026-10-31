"""Human review endpoints.

The reviewer identity always comes from the verified Supabase token; a
client-supplied reviewer name is never trusted.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.core.security import CurrentUser, get_current_user
from app.api.access import require_accessible_document, require_editable_document
from app.database.models import AuditEvent
from app.observability import get_request_id
from app.review.review_service import ReviewService

router = APIRouter()


def _reviewer(user: CurrentUser) -> str:
    return user.email or user.id


def _audit(user: CurrentUser, action: str, document_id: str, metadata: dict | None = None) -> AuditEvent:
    return AuditEvent(user_id=user.id, action=action, resource_type="document",
                      resource_id=str(document_id), request_id=get_request_id(),
                      metadata_json=metadata)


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
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
    document=Depends(require_editable_document),
):
    """Approve extracted data on a document the caller may edit."""
    reviewer = _reviewer(user)
    try:
        result = await ReviewService(db).approve(document.id, reviewer=reviewer)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="No data available for review.") from exc
    db.add(_audit(user, "extraction_approved", document.id))
    logger.info("Document review approval recorded: document_id={} reviewer_id={}", document.id, user.id)
    return result


@router.post("/{document_id}/reject")
async def reject_extraction(
    document_id: str,
    reason: str = "",
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
    document=Depends(require_editable_document),
):
    """Reject extracted data on a document the caller may edit, with a reason."""
    reviewer = _reviewer(user)
    try:
        result = await ReviewService(db).reject(document.id, reason=reason, reviewer=reviewer)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="No data available for review.") from exc
    db.add(_audit(user, "extraction_rejected", document.id))
    logger.info("Document review rejection recorded: document_id={} reviewer_id={}", document.id, user.id)
    return result


@router.put("/{document_id}/edit")
async def edit_extraction(
    document_id: str,
    edits: dict,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
    document=Depends(require_editable_document),
):
    """Edit extracted data on a document the caller may edit."""
    reviewer = _reviewer(user)
    try:
        result = await ReviewService(db).edit(document.id, edits=edits, reviewer=reviewer)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="No data available for review.") from exc
    db.add(_audit(user, "extraction_edited", document.id, {"field_names": list(edits)[:100]}))
    logger.info("Document review edit recorded: document_id={} reviewer_id={}", document.id, user.id)
    return result


@router.get("/{document_id}/audit")
async def get_audit_trail(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    document=Depends(require_editable_document),
):
    """Get the audit trail for a document; restricted to callers with edit rights."""
    service = ReviewService(db)
    trail = await service.get_audit_trail(document.id)
    return {"document_id": str(document.id), "audit_trail": trail}
