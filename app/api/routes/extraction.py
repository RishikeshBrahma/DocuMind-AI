"""Structured data extraction endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db, get_groq_client
from app.core.security import CurrentUser, get_current_user
from app.api.schemas.extraction import (
    ExtractionRequest,
    ExtractionResponse,
    ExtractionResultResponse,
)
from app.database.repositories import DocumentRepository, ExtractionRepository
from app.ai.extraction_chain import ExtractionChain
from app.services.document_processor import document_processor
from app.config import settings
from groq import APITimeoutError, RateLimitError

router = APIRouter()


@router.post("/{document_id}/extract", response_model=ExtractionResponse)
async def extract_data(
    document_id: str,
    request: ExtractionRequest = None,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Trigger structured data extraction from a document in the caller's scope."""
    doc_repo = DocumentRepository(db)
    document = await doc_repo.get_document(document_id, owner_id=user.id, workspace_ids=user.workspace_ids)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    if document.status != "completed":
        document = await document_processor.process_document(db, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    pages = (document.doc_metadata or {}).get("pages") or []
    if document.status != "completed" or not pages:
        processing = (document.doc_metadata or {}).get("processing", {})
        errors = processing.get("errors", [])
        detail = errors[0] if errors else f"Document processing status is '{document.status}'."
        raise HTTPException(status_code=422, detail=detail)

    if not settings.GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="Groq API key is not configured.")
    groq_client = get_groq_client()
    chain = ExtractionChain(groq_client)

    schema_type = request.schema_type if request else "default"
    try:
        result = await chain.extract(document, schema_type=schema_type)
    except APITimeoutError:
        raise HTTPException(status_code=504, detail="Groq extraction request timed out.")
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Groq rate limit reached; retry later.")
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning(f"Groq extraction failed ({type(exc).__name__}) for document {document_id}")
        raise HTTPException(status_code=502, detail="Groq extraction failed.") from exc

    ext_repo = ExtractionRepository(db)
    extraction = await ext_repo.save_extraction(
        document_id=document_id,
        extracted_data=result["data"],
        schema_type=schema_type,
        workspace_id=document.workspace_id,
    )
    from app.database.repositories import AuditRepository
    await AuditRepository(db).log_action(
        document_id=document_id, action="extraction_created",
        workspace_id=document.workspace_id,
        details={"extraction_id": extraction.id, "raw_data": result["data"],
                 "provenance": result["provenance"], "validation": result["validation"]},
    )
    await db.commit()
    response = {"id": extraction.id, "document_id": extraction.document_id,
                "schema_type": extraction.schema_type, "extracted_data": extraction.extracted_data,
                "raw_extracted_data": result["data"], "reviewed_data": None,
                "confidence": extraction.confidence, "status": "completed",
                "created_at": extraction.created_at, "provenance": result["provenance"],
                "validation": result["validation"]}
    logger.info(f"Extraction completed for document {document_id}")
    return response


@router.get("/{document_id}/results", response_model=list[ExtractionResultResponse])
async def get_extraction_results(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Get extraction results for a document in the caller's access scope."""
    document = await DocumentRepository(db).get_document(
        document_id, owner_id=user.id, workspace_ids=user.workspace_ids
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    ext_repo = ExtractionRepository(db)
    results = await ext_repo.get_extractions(document_id)
    output = []
    for extraction in results:
        context = await ext_repo.get_extraction_context(extraction.id, document_id)
        output.append({"id": extraction.id, "document_id": extraction.document_id,
                       "schema_type": extraction.schema_type, "extracted_data": extraction.extracted_data,
                       "raw_extracted_data": context.get("raw_extracted_data", extraction.extracted_data),
                       "reviewed_data": extraction.extracted_data
                       if extraction.review_status in {"edited", "approved", "rejected"} else None,
                       "confidence": extraction.confidence, "review_status": extraction.review_status,
                       "created_at": extraction.created_at,
                       "provenance": context.get("provenance", {}),
                       "validation": context.get("validation", {})})
    return output
