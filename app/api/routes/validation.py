"""Validation and conflict detection endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_db
from app.api.schemas.document import ValidationIssuesResponse
from app.database.repositories import ExtractionRepository
from app.validation.data_quality import DataQualityChecker
from app.validation.conflict_detector import ConflictDetector

router = APIRouter()


@router.get("/{document_id}/issues", response_model=ValidationIssuesResponse)
async def get_validation_issues(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get data quality issues for an extraction."""
    ext_repo = ExtractionRepository(db)
    extraction = await ext_repo.get_latest_extraction(document_id)
    if not extraction:
        raise HTTPException(status_code=404, detail="No extraction found.")

    checker = DataQualityChecker()
    issues = checker.check(extraction.extracted_data)
    return ValidationIssuesResponse(document_id=document_id, issues=issues)


@router.post("/conflicts")
async def detect_conflicts(
    document_ids: list[int],
    db: AsyncSession = Depends(get_db),
):
    """Detect conflicts across multiple documents."""
    ext_repo = ExtractionRepository(db)
    extractions = []
    for doc_id in document_ids:
        ext = await ext_repo.get_latest_extraction(doc_id)
        if ext:
            extractions.append(ext)

    if len(extractions) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 documents with extractions to detect conflicts.",
        )

    detector = ConflictDetector()
    conflicts = detector.detect(extractions)
    return {"conflicts": conflicts, "total": len(conflicts)}
