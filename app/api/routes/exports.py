"""Excel export endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.database.repositories import ExtractionRepository
from app.export.excel_exporter import ExcelExporter
from app.config import settings

router = APIRouter()


@router.get("/{document_id}/excel")
async def export_to_excel(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Export extraction results to Excel."""
    ext_repo = ExtractionRepository(db)
    extraction = await ext_repo.get_latest_extraction(document_id)
    if not extraction:
        raise HTTPException(status_code=404, detail="No extraction found.")

    exporter = ExcelExporter(output_dir=str(settings.EXPORT_DIR))
    file_path = exporter.export(extraction)
    logger.info(f"Excel exported for document {document_id}: {file_path}")

    return FileResponse(
        path=file_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=f"document_{document_id}_extraction.xlsx",
    )


@router.get("/batch/excel")
async def export_batch_to_excel(
    document_ids: str,
    db: AsyncSession = Depends(get_db),
):
    """Export multiple documents to a single Excel file."""
    ids = [int(id.strip()) for id in document_ids.split(",")]
    ext_repo = ExtractionRepository(db)
    extractions = []
    for doc_id in ids:
        ext = await ext_repo.get_latest_extraction(doc_id)
        if ext:
            extractions.append(ext)

    if not extractions:
        raise HTTPException(status_code=404, detail="No extractions found.")

    exporter = ExcelExporter(output_dir=str(settings.EXPORT_DIR))
    file_path = exporter.export_batch(extractions)

    return FileResponse(
        path=file_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="batch_extraction.xlsx",
    )
