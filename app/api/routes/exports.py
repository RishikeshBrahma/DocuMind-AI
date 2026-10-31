"""Excel and CSV export endpoints."""
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.api.access import AccessScope, require_document_scope, resolve_scope
from app.config import settings
from app.core.security import CurrentUser, get_current_user
from app.database.models import AuditEvent
from app.database.repositories import AuditRepository, DocumentRepository, ExtractionRepository
from app.dependencies import get_db
from app.export.excel_exporter import ExcelExporter
from app.observability import get_request_id
from app.validation.conflict_detector import ConflictDetector

router = APIRouter()


async def _load_export_context(db: AsyncSession, scope: AccessScope):
    """Load latest extractions, evidence context, and conflicts within the caller's scope."""
    ext_repo = ExtractionRepository(db)
    extractions = await ext_repo.get_latest_extractions(
        owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
    documents, contexts = {}, {}
    doc_repo = DocumentRepository(db)
    for extraction in extractions:
        documents[extraction.document_id] = await doc_repo.get_document(
            extraction.document_id, owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
        )
        contexts[extraction.id] = await ext_repo.get_extraction_context(
            extraction.id, extraction.document_id
        )
    resolutions = await AuditRepository(db).get_conflict_resolutions(
        document_ids=[str(document_id) for document_id in documents]
    )
    conflicts = ConflictDetector().detect(
        extractions, documents=documents, contexts=contexts, resolutions=resolutions
    )
    return extractions, documents, contexts, conflicts


def _parse_document_ids(document_ids: str) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in document_ids.split(",") if value.strip()))


def _resolved_export_path(path: str, suffix: str) -> Path:
    """Only serve files the exporter wrote directly into the export directory."""
    export_root = Path(settings.EXPORT_DIR).resolve()
    resolved = Path(path).resolve()
    if (resolved.parent != export_root or resolved.suffix.casefold() != suffix
            or not resolved.is_file()):
        raise HTTPException(status_code=404, detail="Export not found.")
    return resolved


def _file_response(path: str):
    resolved = _resolved_export_path(path, ".xlsx")
    return FileResponse(
        path=str(resolved),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=resolved.name,
    )


def _csv_file_response(path: str):
    resolved = _resolved_export_path(path, ".csv")
    return FileResponse(str(resolved), media_type="text/csv; charset=utf-8", filename=resolved.name,
                        headers={"X-Content-Type-Options": "nosniff"})


def _with_conflict_sources(selected_ids: set, documents: dict, all_conflicts: list):
    """Return conflicts touching the selection plus every in-scope source document they cite."""
    relevant = [
        conflict for conflict in all_conflicts
        if any(claim.get("document_id") in selected_ids for claim in conflict.get("claims", []))
    ]
    included_docs = {doc_id: documents[doc_id] for doc_id in selected_ids if doc_id in documents}
    for conflict in relevant:
        for claim in conflict["claims"]:
            doc_id = claim.get("document_id")
            if doc_id in documents:
                included_docs[doc_id] = documents[doc_id]
    return relevant, included_docs


# Static batch routes are declared first so "/batch/..." is never captured as a document id.
@router.get("/batch/excel")
async def export_batch_to_excel(
    document_ids: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Export selected latest records in the caller's scope, including an empty workbook when none match.

    IDs outside the caller's scope are indistinguishable from unknown IDs: both are
    simply omitted, so the response never reveals other tenants' documents.
    """
    requested_ids = _parse_document_ids(document_ids)
    scope = await resolve_scope(db, user)
    all_extractions, documents, contexts, all_conflicts = await _load_export_context(db, scope)
    selected = [item for item in all_extractions if item.document_id in requested_ids]
    selected_ids = {item.document_id for item in selected}
    relevant, included_docs = _with_conflict_sources(selected_ids, documents, all_conflicts)
    path = ExcelExporter(str(settings.EXPORT_DIR)).export_batch(
        selected, contexts=contexts, documents=included_docs, conflicts=relevant,
    )
    db.add(AuditEvent(user_id=user.id, action="batch_export_created", resource_type="document_set",
                      resource_id=",".join(sorted(map(str, selected_ids)))[:128] or None,
                      request_id=get_request_id(),
                      metadata_json={"requested_count": len(requested_ids),
                                     "exported_count": len(selected_ids)}))
    return _file_response(path)


@router.get("/batch/csv")
async def export_batch_to_csv(
    document_ids: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Export in-scope extraction rows to CSV with provenance and review status."""
    requested_ids = _parse_document_ids(document_ids)
    scope = await resolve_scope(db, user)
    extractions, documents, contexts, _ = await _load_export_context(db, scope)
    selected = [item for item in extractions if item.document_id in requested_ids]
    selected_ids = {item.document_id for item in selected}
    export_root = Path(settings.EXPORT_DIR)
    export_root.mkdir(parents=True, exist_ok=True)
    path = ExcelExporter(str(export_root)).export_csv_batch(
        selected, documents=documents, contexts=contexts, prefix="batch_extraction",
    )
    db.add(AuditEvent(user_id=user.id, action="batch_csv_export_created", resource_type="document_set",
                      resource_id=",".join(sorted(map(str, selected_ids)))[:128] or None,
                      request_id=get_request_id(),
                      metadata_json={"requested_count": len(requested_ids),
                                     "exported_count": len(selected_ids)}))
    return _csv_file_response(path)


@router.get("/{document_id}/excel")
async def export_to_excel(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Export original/reviewed values with their audit and evidence context."""
    await require_document_scope(db, [document_id], user, action="export")
    scope = await resolve_scope(db, user)
    all_extractions, documents, contexts, all_conflicts = await _load_export_context(db, scope)
    extraction = next((item for item in all_extractions if item.document_id == document_id), None)
    if extraction is None:
        raise HTTPException(status_code=404, detail="No extraction found.")
    relevant, included_docs = _with_conflict_sources({document_id}, documents, all_conflicts)
    path = ExcelExporter(str(settings.EXPORT_DIR)).export(
        extraction, document=documents.get(document_id), context=contexts.get(extraction.id),
        conflicts=relevant, source_documents=included_docs,
    )
    db.add(AuditEvent(user_id=user.id, action="export_created", resource_type="document",
                      resource_id=document_id, request_id=get_request_id()))
    logger.info("Excel exported for document {}: {}", document_id, Path(path).name)
    return _file_response(path)


@router.get("/{document_id}/csv")
async def export_to_csv(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Export field values with source and review provenance in a flat CSV."""
    await require_document_scope(db, [document_id], user, action="export_csv")
    scope = await resolve_scope(db, user)
    extractions, documents, contexts, _ = await _load_export_context(db, scope)
    extraction = next((item for item in extractions if item.document_id == document_id), None)
    if extraction is None:
        raise HTTPException(status_code=404, detail="No extraction found.")
    path = ExcelExporter(str(settings.EXPORT_DIR)).export_csv(
        extraction, document=documents.get(document_id), context=contexts.get(extraction.id),
    )
    db.add(AuditEvent(user_id=user.id, action="csv_export_created", resource_type="document",
                      resource_id=document_id, request_id=get_request_id()))
    return _csv_file_response(path)
