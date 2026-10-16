"""Structured data extraction endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db, get_groq_client
from app.api.schemas.extraction import (
    ExtractionRequest,
    ExtractionResponse,
    ExtractionResultResponse,
)
from app.database.repositories import DocumentRepository, ExtractionRepository
from app.ai.extraction_chain import ExtractionChain

router = APIRouter()


@router.post("/{document_id}/extract", response_model=ExtractionResponse)
async def extract_data(
    document_id: int,
    request: ExtractionRequest = None,
    db: AsyncSession = Depends(get_db),
):
    """Trigger structured data extraction from a document."""
    doc_repo = DocumentRepository(db)
    document = await doc_repo.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    groq_client = get_groq_client()
    chain = ExtractionChain(groq_client)

    schema_type = request.schema_type if request else "default"
    result = await chain.extract(document, schema_type=schema_type)

    ext_repo = ExtractionRepository(db)
    extraction = await ext_repo.save_extraction(
        document_id=document_id,
        extracted_data=result,
        schema_type=schema_type,
    )
    logger.info(f"Extraction completed for document {document_id}")
    return extraction


@router.get("/{document_id}/results", response_model=list[ExtractionResultResponse])
async def get_extraction_results(
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get extraction results for a document."""
    ext_repo = ExtractionRepository(db)
    results = await ext_repo.get_extractions(document_id)
    return results
