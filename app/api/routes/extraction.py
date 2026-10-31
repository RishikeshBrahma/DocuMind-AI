"""Structured data extraction endpoints."""
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db, get_groq_client
from app.api.schemas.extraction import (
    ExtractionRequest,
    ExtractionFieldSpec,
    ExtractionResponse,
    ExtractionResultResponse,
    ExtractionTemplateCreate,
    ExtractionTemplateUpdate,
)
from app.database.repositories import DocumentRepository, ExtractionRepository
from app.ai.extraction_chain import ExtractionChain
from app.services.document_processor import document_processor
from app.config import settings
from groq import APITimeoutError, RateLimitError
from app.access import require_document_access, require_document_edit, require_role
from app.database.models import AuditEvent, ExtractionTemplate
from app.observability import get_request_id

router = APIRouter()


def _template_json(template: ExtractionTemplate) -> dict:
    return {"id": template.id, "owner_id": template.owner_id, "name": template.name,
            "description": template.description, "schema_version": template.schema_version,
            "fields": template.fields or [], "is_system": template.is_system,
            "archived": template.archived, "created_at": template.created_at,
            "updated_at": template.updated_at}


async def _seed_system_templates(db: AsyncSession) -> None:
    defaults = {
        "research_paper": ["title", "authors", "abstract", "publication_date", "journal", "doi", "keywords", "methodology", "key_findings", "conclusions"],
        "clinical_trial": ["title", "entity", "trial_id", "phase", "sponsor", "condition", "intervention", "primary_outcome", "secondary_outcomes", "enrollment", "start_date", "completion_date", "results_summary"],
        "patent": ["title", "patent_number", "inventors", "assignee", "filing_date", "grant_date", "abstract", "claims"],
    }
    existing = set((await db.scalars(select(ExtractionTemplate.name).where(
        ExtractionTemplate.is_system.is_(True)
    ))).all())
    for name, fields in defaults.items():
        if name not in existing:
            db.add(ExtractionTemplate(
                owner_id=None, name=name.replace("_", " ").title(), description=f"System {name.replace('_', ' ')} extraction schema.",
                fields=[{"name": field, "data_type": "text", "required": field == "title"}
                        for field in fields], is_system=True, schema_version=1,
            ))
    await db.flush()


async def _visible_template(db: AsyncSession, template_id: int, request: Request) -> ExtractionTemplate:
    template = await db.get(ExtractionTemplate, template_id)
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    if template is None or (not template.is_system and template.owner_id != user_id and role != "admin"):
        raise HTTPException(status_code=404, detail="Extraction template not found.")
    return template


@router.get("/templates")
async def list_extraction_templates(request: Request, db: AsyncSession = Depends(get_db)):
    await _seed_system_templates(db)
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    statement = select(ExtractionTemplate).where(
        ExtractionTemplate.archived.is_(False),
        (ExtractionTemplate.is_system.is_(True) | (ExtractionTemplate.owner_id == user_id)),
    )
    if role == "admin":
        statement = select(ExtractionTemplate).where(ExtractionTemplate.archived.is_(False))
    rows = (await db.scalars(statement.order_by(ExtractionTemplate.is_system.desc(), ExtractionTemplate.name))).all()
    return {"templates": [_template_json(item) for item in rows]}


@router.get("/templates/{template_id}")
async def get_extraction_template(template_id: int, request: Request,
                                 db: AsyncSession = Depends(get_db)):
    template = await _visible_template(db, template_id, request)
    if template.archived and getattr(request.state, "user_role", None) != "admin":
        raise HTTPException(status_code=404, detail="Extraction template not found.")
    return _template_json(template)


@router.post("/templates")
async def create_extraction_template(body: ExtractionTemplateCreate, request: Request,
                                     db: AsyncSession = Depends(get_db)):
    await require_role(db, request, "editor", action="create_extraction_template")
    user_id = getattr(request.state, "user_id", None)
    template = ExtractionTemplate(owner_id=user_id, name=body.name.strip(), description=body.description,
                                  fields=[field.model_dump() for field in body.fields], schema_version=1)
    db.add(template)
    await db.flush()
    db.add(AuditEvent(user_id=user_id, action="extraction_template_created", resource_type="extraction_template",
                      resource_id=str(template.id), request_id=get_request_id()))
    return _template_json(template)


@router.patch("/templates/{template_id}")
async def update_extraction_template(template_id: int, body: ExtractionTemplateUpdate,
                                     request: Request, db: AsyncSession = Depends(get_db)):
    template = await _visible_template(db, template_id, request)
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    if template.is_system:
        await require_role(db, request, "admin", action="edit_system_extraction_template")
    else:
        await require_role(db, request, "editor", action="edit_extraction_template")
        if template.owner_id != user_id and role != "admin":
            raise HTTPException(status_code=404, detail="Extraction template not found.")
    updates = body.model_dump(exclude_unset=True)
    if "name" in updates:
        template.name = updates["name"].strip()
    if "description" in updates:
        template.description = updates["description"] or ""
    if "fields" in updates:
        template.fields = [field.model_dump() for field in body.fields]
        template.schema_version += 1
    template.updated_at = datetime.utcnow()
    db.add(AuditEvent(user_id=user_id, action="extraction_template_updated", resource_type="extraction_template",
                      resource_id=str(template.id), request_id=get_request_id(),
                      metadata_json={"schema_version": template.schema_version}))
    return _template_json(template)


@router.post("/templates/{template_id}/duplicate")
async def duplicate_extraction_template(template_id: int, request: Request,
                                        db: AsyncSession = Depends(get_db)):
    source = await _visible_template(db, template_id, request)
    await require_role(db, request, "editor", action="duplicate_extraction_template")
    duplicate = ExtractionTemplate(owner_id=getattr(request.state, "user_id", None),
        name=f"{source.name} copy"[:120], description=source.description,
        fields=[dict(field) for field in (source.fields or [])], schema_version=1)
    db.add(duplicate)
    await db.flush()
    return _template_json(duplicate)


@router.post("/templates/{template_id}/archive")
async def archive_extraction_template(template_id: int, request: Request,
                                      db: AsyncSession = Depends(get_db)):
    template = await _visible_template(db, template_id, request)
    await require_role(db, request, "editor", action="archive_extraction_template")
    if template.is_system:
        raise HTTPException(status_code=409, detail="System templates cannot be archived; duplicate it first.")
    if template.owner_id != getattr(request.state, "user_id", None) and getattr(request.state, "user_role", None) != "admin":
        raise HTTPException(status_code=404, detail="Extraction template not found.")
    template.archived = True
    template.updated_at = datetime.utcnow()
    return {"archived": True, "id": template.id}


@router.post("/{document_id}/extract", response_model=ExtractionResponse)
async def extract_data(
    http_request: Request,
    document_id: int,
    request: ExtractionRequest = None,
    db: AsyncSession = Depends(get_db),
):
    """Trigger structured data extraction from a document."""
    request = request or ExtractionRequest()
    doc_repo = DocumentRepository(db)
    document = await doc_repo.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_edit(db, document, http_request, action="extract")

    if document.status != "completed":
        document = await document_processor.process_document(db, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if document.status != "completed" or not document.processed_text:
        processing = (document.metadata_json or {}).get("processing", {})
        errors = processing.get("errors", [])
        detail = errors[0] if errors else f"Document processing status is '{document.status}'."
        raise HTTPException(status_code=422, detail=detail)

    if not settings.GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="Groq API key is not configured.")
    groq_client = get_groq_client()
    chain = ExtractionChain(groq_client)

    template = None
    template_snapshot = None
    if request.template_id is not None:
        template = await _visible_template(db, request.template_id, http_request)
        if template.archived:
            raise HTTPException(status_code=404, detail="Extraction template not found.")
        if request.field_specs or request.custom_fields:
            raise HTTPException(status_code=422, detail="Select either a saved template or custom fields, not both.")
        template_snapshot = {"id": template.id, "name": template.name,
                             "schema_version": template.schema_version,
                             "fields": [dict(field) for field in (template.fields or [])]}
        field_specs = [ExtractionFieldSpec.model_validate(item).model_dump()
                       for item in template_snapshot["fields"]]
        schema_type = f"template_{template.id}_v{template.schema_version}"
    else:
        schema_type = request.schema_type
        field_specs = [item.model_dump() for item in (request.field_specs or [])]
    if request.custom_fields and not field_specs:
        try:
            field_specs = [ExtractionFieldSpec(name=field).model_dump()
                           for field in dict.fromkeys(request.custom_fields)]
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Custom fields must use safe identifier names.") from exc
    if field_specs:
        names = [item["name"] for item in field_specs]
        if len(names) != len(set(names)):
            raise HTTPException(status_code=422, detail="Extraction field names must be unique.")
    try:
        result = await chain.extract(document, schema_type=schema_type,
                                     field_specs=field_specs or None)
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
        template_id=template.id if template else None,
        template_version=template.schema_version if template else None,
        template_snapshot=template_snapshot,
    )
    from app.database.repositories import AuditRepository
    await AuditRepository(db).log_action(
        document_id=document_id, action="extraction_created",
        details={"extraction_id": extraction.id, "raw_data": result["data"],
                 "provenance": result["provenance"], "validation": result["validation"],
                 "field_specs": field_specs},
    )
    db.add(AuditEvent(user_id=getattr(http_request.state, "user_id", None), action="extraction_completed", resource_type="document", resource_id=str(document_id), request_id=get_request_id(), metadata_json={"extraction_id": extraction.id, "schema_type": schema_type}))
    response = {"id": extraction.id, "document_id": extraction.document_id,
                "schema_type": extraction.schema_type, "extracted_data": extraction.extracted_data,
                "raw_extracted_data": result["data"], "reviewed_data": None,
                "confidence": extraction.confidence, "status": "completed",
                "created_at": extraction.created_at, "provenance": result["provenance"],
                "validation": result["validation"], "template_id": extraction.template_id,
                "template_version": extraction.template_version,
                "template_snapshot": extraction.template_snapshot}
    logger.info(f"Extraction completed for document {document_id}")
    return response


@router.get("/{document_id}/results", response_model=list[ExtractionResultResponse])
async def get_extraction_results(
    request: Request,
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get extraction results for a document."""
    document = await DocumentRepository(db).get_document(document_id)
    await require_document_access(db, document, request, action="read_extraction")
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
                       "validation": context.get("validation", {}),
                       "template_id": context.get("template_id"),
                       "template_version": context.get("template_version"),
                       "template_snapshot": context.get("template_snapshot"),
                       "reviewer": context.get("reviewer"),
                       "reviewed_at": context.get("reviewed_at")})
    return output
