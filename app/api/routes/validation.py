"""Validation and explicit conflict review endpoints."""
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas.document import ValidationIssuesResponse
from app.database.repositories import (
    AuditRepository, DocumentRepository, ExtractionRepository,
)
from app.dependencies import get_db
from app.validation.conflict_detector import ConflictDetector
from app.validation.data_quality import DataQualityChecker
from app.access import accessible_document_ids, require_document_access, require_document_edit, require_document_scope
from app.database.models import AuditEvent
from app.observability import get_request_id

router = APIRouter()


class ConflictResolutionRequest(BaseModel):
    decision: Literal["accept_claim", "custom_value"]
    reviewer: str = "anonymous"
    selected_document_id: int | None = None
    value: Any = None

    @model_validator(mode="after")
    def require_explicit_value(self):
        if self.decision == "accept_claim" and self.selected_document_id is None:
            raise ValueError("selected_document_id is required to accept a claim.")
        if self.decision == "custom_value" and self.value is None:
            raise ValueError("value is required for a custom resolution.")
        return self


async def _conflict_context(db: AsyncSession, document_ids: list[int] | None = None):
    ext_repo = ExtractionRepository(db)
    extractions = await ext_repo.get_latest_extractions(document_ids)
    documents = {}
    contexts = {}
    doc_repo = DocumentRepository(db)
    for extraction in extractions:
        documents[extraction.document_id] = await doc_repo.get_document(extraction.document_id)
        contexts[extraction.id] = await ext_repo.get_extraction_context(
            extraction.id, extraction.document_id
        )
    resolutions = await AuditRepository(db).get_conflict_resolutions(document_ids)
    conflicts, ambiguities = ConflictDetector().detect_with_ambiguities(
        extractions, documents=documents, contexts=contexts, resolutions=resolutions
    )
    return extractions, conflicts, ambiguities


@router.get("/{document_id}/issues", response_model=ValidationIssuesResponse)
async def get_validation_issues(document_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    """Get data quality issues for an extraction."""
    document = await DocumentRepository(db).get_document(document_id)
    await require_document_access(db, document, request, action="read_validation")
    extraction = await ExtractionRepository(db).get_latest_extraction(document_id)
    if not extraction:
        raise HTTPException(status_code=404, detail="No extraction found.")
    context = await ExtractionRepository(db).get_extraction_context(extraction.id, document_id)
    stored_validation = context.get("validation", {})
    issues = stored_validation.get("quality_issues") or DataQualityChecker().check(extraction.extracted_data)
    issues = list(issues)
    issues.extend({
        "field": item.get("field", ""), "issue_type": "schema",
        "message": item.get("message", "Schema validation failed."), "severity": "error",
    } for item in stored_validation.get("errors", []))
    return ValidationIssuesResponse(document_id=document_id, issues=issues)


@router.post("/conflicts")
async def detect_conflicts(
    document_ids: list[int], request: Request, db: AsyncSession = Depends(get_db)
):
    """Detect and return unresolved or previously resolved same-entity claims."""
    if len(set(document_ids)) < 2:
        raise HTTPException(status_code=400, detail="Provide at least 2 distinct document IDs.")
    allowed = set(await accessible_document_ids(db, getattr(request.state, "user_id", None), getattr(request.state, "user_role", None)))
    await require_document_scope(db, document_ids, allowed, request, action="detect_conflicts")
    extractions, conflicts, ambiguities = await _conflict_context(db, document_ids)
    if len(extractions) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 documents with extractions to detect conflicts.",
        )
    return {
        "conflicts": conflicts,
        "total": len(conflicts),
        "unresolved": sum(conflict["status"] == "unresolved" for conflict in conflicts),
        "resolved": sum(conflict["status"] == "resolved" for conflict in conflicts),
        "identity_ambiguities": ambiguities,
        "ambiguous": len(ambiguities),
    }


@router.post("/conflicts/{conflict_id}/resolve")
async def resolve_conflict(
    conflict_id: str,
    request: ConflictResolutionRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Record an explicit decision without changing either extraction."""
    allowed_ids = await accessible_document_ids(db, getattr(http_request.state, "user_id", None), getattr(http_request.state, "user_role", None))
    _, conflicts, _ = await _conflict_context(db, allowed_ids)
    conflict = next((item for item in conflicts if item["conflict_id"] == conflict_id), None)
    if conflict is None:
        raise HTTPException(status_code=404, detail="Conflict no longer exists.")
    for claim in conflict["claims"]:
        document = await DocumentRepository(db).get_document(claim["document_id"])
        await require_document_edit(db, document, http_request, action="resolve_conflict")

    details = {
        "conflict_id": conflict_id,
        "entity_key": conflict["entity_key"],
        "field": conflict["field"],
        "decision": request.decision,
        "status": "resolved",
        "conflict_snapshot": conflict["claims"],
    }
    if request.decision == "accept_claim":
        claim = next(
            (claim for claim in conflict["claims"]
             if claim["document_id"] == request.selected_document_id), None
        )
        if claim is None:
            raise HTTPException(status_code=422, detail="Selected document is not a claim in this conflict.")
        details.update({
            "selected_document_id": claim["document_id"],
            "resolution_value": claim["value"],
            "resolution_evidence_status": claim["verification_status"],
        })
    else:
        details.update({
            "resolution_value": request.value,
            "resolution_evidence_status": "unverified",
        })

    await AuditRepository(db).log_action(
        document_id=conflict["claims"][0]["document_id"],
        action="conflict_resolved",
        reviewer=getattr(http_request.state, "user_email", request.reviewer),
        details=details,
    )
    db.add(AuditEvent(user_id=getattr(http_request.state, "user_id", None), action="conflict_resolved", resource_type="conflict", resource_id=conflict_id, request_id=get_request_id(), metadata_json={"decision": request.decision, "document_ids": [claim["document_id"] for claim in conflict["claims"]]}))
    return {"conflict_id": conflict_id, "status": "resolved", "resolution": details}
