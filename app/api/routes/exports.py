"""Excel export endpoints."""
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.config import settings
from app.core.security import CurrentUser, get_current_user
from app.database.repositories import AuditRepository, DocumentRepository, ExtractionRepository
from app.dependencies import get_db
from app.export.excel_exporter import ExcelExporter
from app.validation.conflict_detector import ConflictDetector

router = APIRouter()


async def _load_export_context(db: AsyncSession, owner_id: str, workspace_ids=None):
    ext_repo = ExtractionRepository(db)
    extractions = await ext_repo.get_latest_extractions(owner_id=owner_id, workspace_ids=workspace_ids)
    documents, contexts = {}, {}
    doc_repo = DocumentRepository(db)
    for extraction in extractions:
        documents[extraction.document_id] = await doc_repo.get_document(
            extraction.document_id, owner_id=owner_id, workspace_ids=workspace_ids
        )
        contexts[extraction.id] = await ext_repo.get_extraction_context(
            extraction.id, extraction.document_id
        )
    resolutions = await AuditRepository(db).get_conflict_resolutions()
    conflicts = ConflictDetector().detect(
        extractions, documents=documents, contexts=contexts, resolutions=resolutions
    )
    return extractions, documents, contexts, conflicts


def _file_response(path: str):
    return FileResponse(
        path=path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=Path(path).name,
    )


@router.get("/{document_id}/excel")
async def export_to_excel(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Export original/reviewed values with their audit and evidence context."""
    all_extractions, documents, contexts, all_conflicts = await _load_export_context(db, user.id, user.workspace_ids)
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
    logger.info("Excel exported for document {}: {}", document_id, Path(path).name)
    return _file_response(path)


@router.get("/batch/excel")
async def export_batch_to_excel(
    document_ids: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Export selected latest records the caller owns, including an empty workbook when none exist."""
    try:
        requested_ids = list(dict.fromkeys(value.strip() for value in document_ids.split(",") if value.strip()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="document_ids must be comma-separated IDs.") from exc
    all_extractions, documents, contexts, all_conflicts = await _load_export_context(db, user.id, user.workspace_ids)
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
    return _file_response(path)
