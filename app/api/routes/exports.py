"""Excel export endpoints."""
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.config import settings
from app.database.repositories import AuditRepository, DocumentRepository, ExtractionRepository
from app.dependencies import get_db
from app.export.excel_exporter import ExcelExporter
from app.validation.conflict_detector import ConflictDetector
from app.access import accessible_document_ids, require_document_scope
from app.database.models import AuditEvent
from app.observability import get_request_id

router = APIRouter()


async def _load_export_context(db: AsyncSession, allowed_document_ids: list[int]):
    ext_repo = ExtractionRepository(db)
    extractions = await ext_repo.get_latest_extractions(allowed_document_ids)
    documents, contexts = {}, {}
    doc_repo = DocumentRepository(db)
    for extraction in extractions:
        documents[extraction.document_id] = await doc_repo.get_document(extraction.document_id)
        contexts[extraction.id] = await ext_repo.get_extraction_context(
            extraction.id, extraction.document_id
        )
    resolutions = await AuditRepository(db).get_conflict_resolutions(allowed_document_ids)
    conflicts = ConflictDetector().detect(
        extractions, documents=documents, contexts=contexts, resolutions=resolutions
    )
    return extractions, documents, contexts, conflicts


def _file_response(path: str):
    export_root = Path(settings.EXPORT_DIR).resolve()
    resolved = Path(path).resolve()
    if resolved.parent != export_root or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Export not found.")
    return FileResponse(
        path=str(resolved),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=Path(path).name,
    )


def _csv_file_response(path: str):
    export_root = Path(settings.EXPORT_DIR).resolve()
    resolved = Path(path).resolve()
    if resolved.parent != export_root or resolved.suffix.casefold() != ".csv" or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Export not found.")
    return FileResponse(str(resolved), media_type="text/csv; charset=utf-8", filename=resolved.name,
                        headers={"X-Content-Type-Options": "nosniff"})


@router.get("/{document_id:int}/excel")
async def export_to_excel(document_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    """Export original/reviewed values with their audit and evidence context."""
    user_id = getattr(request.state, "user_id", None)
    allowed_ids = await accessible_document_ids(db, user_id, getattr(request.state, "user_role", None))
    await require_document_scope(db, [document_id], allowed_ids, request, action="export")
    all_extractions, documents, contexts, all_conflicts = await _load_export_context(db, allowed_ids)
    extraction = next((item for item in all_extractions if item.document_id == document_id), None)
    if extraction is None:
        raise HTTPException(status_code=404, detail="No extraction found.")
    relevant = [
        conflict for conflict in all_conflicts
        if any(claim.get("document_id") == document_id for claim in conflict.get("claims", []))
    ]
    included_docs = {document_id: documents[document_id]}
    for conflict in relevant:
        for claim in conflict["claims"]:
            doc_id = claim.get("document_id")
            if doc_id in documents:
                included_docs[doc_id] = documents[doc_id]
    path = ExcelExporter(str(settings.EXPORT_DIR)).export(
        extraction, document=documents.get(document_id), context=contexts.get(extraction.id),
        conflicts=relevant, source_documents=included_docs,
    )
    db.add(AuditEvent(user_id=user_id, action="export_created", resource_type="document", resource_id=str(document_id), request_id=get_request_id()))
    logger.info("Excel exported for document {}: {}", document_id, Path(path).name)
    return _file_response(path)


@router.get("/{document_id:int}/csv")
async def export_to_csv(document_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    """Export field values with source and review provenance in a flat CSV."""
    user_id = getattr(request.state, "user_id", None)
    allowed_ids = await accessible_document_ids(db, user_id, getattr(request.state, "user_role", None))
    await require_document_scope(db, [document_id], allowed_ids, request, action="export_csv")
    extractions, documents, contexts, _ = await _load_export_context(db, allowed_ids)
    extraction = next((item for item in extractions if item.document_id == document_id), None)
    if extraction is None:
        raise HTTPException(status_code=404, detail="No extraction found.")
    path = ExcelExporter(str(settings.EXPORT_DIR)).export_csv(
        extraction, document=documents.get(document_id), context=contexts.get(extraction.id),
    )
    db.add(AuditEvent(user_id=user_id, action="csv_export_created", resource_type="document",
                      resource_id=str(document_id), request_id=get_request_id()))
    return _csv_file_response(path)


@router.get("/batch/excel")
async def export_batch_to_excel(document_ids: str, request: Request, db: AsyncSession = Depends(get_db)):
    """Export selected latest records, including an empty workbook when none exist."""
    try:
        requested_ids = list(dict.fromkeys(int(value.strip()) for value in document_ids.split(",") if value.strip()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="document_ids must be comma-separated integers.") from exc
    allowed_ids = await accessible_document_ids(db, getattr(request.state, "user_id", None), getattr(request.state, "user_role", None))
    if not settings.AUTH_ENABLED:
        # Preserve the single-user development contract where an empty match
        # is a valid empty workbook request.
        requested_ids = [document_id for document_id in requested_ids if document_id in set(allowed_ids)]
    await require_document_scope(db, requested_ids, allowed_ids, request, action="batch_export")
    all_extractions, documents, contexts, all_conflicts = await _load_export_context(db, allowed_ids)
    selected = [item for item in all_extractions if item.document_id in requested_ids]
    selected_ids = {item.document_id for item in selected}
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
    path = ExcelExporter(str(settings.EXPORT_DIR)).export_batch(
        selected, contexts=contexts, documents=included_docs, conflicts=relevant,
    )
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="batch_export_created", resource_type="document_set", resource_id=",".join(map(str, sorted(selected_ids))), request_id=get_request_id()))
    return _file_response(path)


@router.get("/batch/csv")
async def export_batch_to_csv(document_ids: str, request: Request, db: AsyncSession = Depends(get_db)):
    """Export authorized extraction rows to CSV with provenance and review status."""
    try:
        requested_ids = list(dict.fromkeys(int(value.strip()) for value in document_ids.split(",") if value.strip()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="document_ids must be comma-separated integers.") from exc
    user_id = getattr(request.state, "user_id", None)
    allowed_ids = await accessible_document_ids(db, user_id, getattr(request.state, "user_role", None))
    await require_document_scope(db, requested_ids, allowed_ids, request, action="batch_csv_export")
    extractions, documents, contexts, _ = await _load_export_context(db, allowed_ids)
    selected = [item for item in extractions if item.document_id in requested_ids]
    export_root = Path(settings.EXPORT_DIR)
    export_root.mkdir(parents=True, exist_ok=True)
    path = ExcelExporter(str(export_root)).export_csv_batch(
        selected, documents=documents, contexts=contexts, prefix="batch_extraction",
    )
    db.add(AuditEvent(user_id=user_id, action="batch_csv_export_created", resource_type="document_set",
                      resource_id=",".join(map(str, sorted({item.document_id for item in selected}))),
                      request_id=get_request_id()))
    return _csv_file_response(path)
