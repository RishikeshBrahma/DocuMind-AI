"""Structured data extraction endpoints."""
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db, get_groq_client
from app.core.security import CurrentUser, get_current_user
from app.api.access import require_accessible_document, require_editable_document
from app.api.schemas.extraction import (
    ExtractionRequest,
    ExtractionFieldSpec,
    ExtractionResponse,
    ExtractionResultResponse,
    ExtractionTemplateCreate,
    ExtractionTemplateUpdate,
)
from app.database.models import AuditEvent, ExtractionTemplate
from app.database.repositories import AuditRepository, ExtractionRepository
from app.ai.extraction_chain import ExtractionChain
from app.services.document_processor import document_processor
from app.observability import get_request_id
from app.config import settings
from groq import APITimeoutError, RateLimitError

router = APIRouter()

_SYSTEM_TEMPLATES = {
    "research_paper": ["title", "authors", "abstract", "publication_date", "journal", "doi",
                       "keywords", "methodology", "key_findings", "conclusions"],
    "clinical_trial": ["title", "entity", "trial_id", "phase", "sponsor", "condition", "intervention",
                       "primary_outcome", "secondary_outcomes", "enrollment", "start_date",
                       "completion_date", "results_summary"],
    "patent": ["title", "patent_number", "inventors", "assignee", "filing_date", "grant_date",
               "abstract", "claims"],
}


def _template_json(template: ExtractionTemplate) -> dict:
    return {"id": str(template.id), "owner_id": str(template.owner_id) if template.owner_id else None,
            "name": template.name, "description": template.description,
            "schema_version": template.schema_version, "fields": template.fields or [],
            "is_system": template.is_system, "archived": template.archived,
            "created_at": template.created_at, "updated_at": template.updated_at}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def _seed_system_templates(db: AsyncSession) -> None:
    existing = set((await db.scalars(select(ExtractionTemplate.name).where(
        ExtractionTemplate.is_system.is_(True)
    ))).all())
    for key, fields in _SYSTEM_TEMPLATES.items():
        name = key.replace("_", " ").title()
        if name not in existing:
            db.add(ExtractionTemplate(
                owner_id=None, name=name, description=f"System {key.replace('_', ' ')} extraction schema.",
                fields=[{"name": field, "data_type": "text", "required": field == "title"}
                        for field in fields], is_system=True, schema_version=1,
            ))
    await db.flush()


async def _visible_template(db: AsyncSession, template_id: str, user: CurrentUser) -> ExtractionTemplate:
    """System templates are readable by everyone; user templates only by their owner."""
    try:
        template = await db.get(ExtractionTemplate, str(uuid.UUID(str(template_id))))
    except ValueError:  # malformed id: never reaches Postgres
        template = None
    if template is None or (not template.is_system and str(template.owner_id) != str(user.id)):
        raise HTTPException(status_code=404, detail="Extraction template not found.")
    return template


async def _owned_template(db: AsyncSession, template_id: str, user: CurrentUser) -> ExtractionTemplate:
    """A template the caller may modify. System templates are read-only (duplicate them)."""
    template = await _visible_template(db, template_id, user)
    if template.is_system:
        raise HTTPException(status_code=409, detail="System templates are read-only; duplicate it first.")
    return template


def _audit(user: CurrentUser, action: str, resource_type: str, resource_id: str,
           metadata: dict | None = None) -> AuditEvent:
    return AuditEvent(user_id=user.id, action=action, resource_type=resource_type,
                      resource_id=str(resource_id), request_id=get_request_id(),
                      metadata_json=metadata)


@router.get("/templates")
async def list_extraction_templates(
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """List system templates plus the caller's own non-archived templates."""
    await _seed_system_templates(db)
    statement = select(ExtractionTemplate).where(
        ExtractionTemplate.archived.is_(False),
        ExtractionTemplate.is_system.is_(True) | (ExtractionTemplate.owner_id == user.id),
    ).order_by(ExtractionTemplate.is_system.desc(), ExtractionTemplate.name)
    rows = (await db.scalars(statement)).all()
    return {"templates": [_template_json(item) for item in rows]}


@router.get("/templates/{template_id}")
async def get_extraction_template(
    template_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    template = await _visible_template(db, template_id, user)
    if template.archived:
        raise HTTPException(status_code=404, detail="Extraction template not found.")
    return _template_json(template)


@router.post("/templates")
async def create_extraction_template(
    body: ExtractionTemplateCreate,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    template = ExtractionTemplate(owner_id=user.id, name=body.name.strip(), description=body.description,
                                  fields=[field.model_dump() for field in body.fields], schema_version=1)
    db.add(template)
    await db.flush()
    db.add(_audit(user, "extraction_template_created", "extraction_template", template.id))
    return _template_json(template)


@router.patch("/templates/{template_id}")
async def update_extraction_template(
    template_id: str,
    body: ExtractionTemplateUpdate,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    template = await _owned_template(db, template_id, user)
    if template.archived:
        raise HTTPException(status_code=404, detail="Extraction template not found.")
    updates = body.model_dump(exclude_unset=True)
    if "name" in updates and updates["name"] is not None:
        template.name = updates["name"].strip()
    if "description" in updates:
        template.description = updates["description"] or ""
    if "fields" in updates and body.fields is not None:
        template.fields = [field.model_dump() for field in body.fields]
        template.schema_version += 1
    template.updated_at = _utcnow()
    db.add(_audit(user, "extraction_template_updated", "extraction_template", template.id,
                  {"schema_version": template.schema_version}))
    return _template_json(template)


@router.post("/templates/{template_id}/duplicate")
async def duplicate_extraction_template(
    template_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    source = await _visible_template(db, template_id, user)
    duplicate = ExtractionTemplate(owner_id=user.id, name=f"{source.name} copy"[:120],
                                   description=source.description,
                                   fields=[dict(field) for field in (source.fields or [])],
                                   schema_version=1)
    db.add(duplicate)
    await db.flush()
    db.add(_audit(user, "extraction_template_created", "extraction_template", duplicate.id,
                  {"duplicated_from": str(source.id)}))
    return _template_json(duplicate)


@router.post("/templates/{template_id}/archive")
async def archive_extraction_template(
    template_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    template = await _owned_template(db, template_id, user)
    template.archived = True
    template.updated_at = _utcnow()
    db.add(_audit(user, "extraction_template_archived", "extraction_template", template.id))
    return {"archived": True, "id": str(template.id)}


@router.post("/{document_id}/extract", response_model=ExtractionResponse)
async def extract_data(
    document_id: str,
    request: ExtractionRequest = None,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Trigger structured data extraction from a document the caller may edit."""
    request = request or ExtractionRequest()
    document = await require_editable_document(document_id, db, user)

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

    template = None
    template_snapshot = None
    if request.template_id is not None:
        template = await _visible_template(db, request.template_id, user)
        if template.archived:
            raise HTTPException(status_code=404, detail="Extraction template not found.")
        if request.field_specs or request.custom_fields:
            raise HTTPException(status_code=422, detail="Select either a saved template or custom fields, not both.")
        template_snapshot = {"id": str(template.id), "name": template.name,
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

    if not settings.GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="Groq API key is not configured.")
    groq_client = get_groq_client()
    chain = ExtractionChain(groq_client)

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
        workspace_id=document.workspace_id,
        template_id=str(template.id) if template else None,
        template_version=template.schema_version if template else None,
        template_snapshot=template_snapshot,
    )
    await AuditRepository(db).log_action(
        document_id=document_id, action="extraction_created",
        reviewer=user.email or user.id,
        workspace_id=document.workspace_id,
        details={"extraction_id": str(extraction.id), "raw_data": result["data"],
                 "provenance": result["provenance"], "validation": result["validation"],
                 "field_specs": field_specs},
    )
    db.add(_audit(user, "extraction_completed", "document", document_id,
                  {"extraction_id": str(extraction.id), "schema_type": schema_type}))
    await db.commit()
    response = {"id": str(extraction.id), "document_id": str(extraction.document_id),
                "schema_type": extraction.schema_type, "extracted_data": extraction.extracted_data,
                "raw_extracted_data": result["data"], "reviewed_data": None,
                "confidence": extraction.confidence, "status": "completed",
                "created_at": extraction.created_at, "provenance": result["provenance"],
                "validation": result["validation"],
                "template_id": str(extraction.template_id) if extraction.template_id else None,
                "template_version": extraction.template_version,
                "template_snapshot": extraction.template_snapshot}
    logger.info(f"Extraction completed for document {document_id}")
    return response


@router.get("/{document_id}/results", response_model=list[ExtractionResultResponse])
async def get_extraction_results(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Get extraction results for a document in the caller's access scope."""
    await require_accessible_document(document_id, db, user)
    ext_repo = ExtractionRepository(db)
    results = await ext_repo.get_extractions(document_id)
    output = []
    for extraction in results:
        context = await ext_repo.get_extraction_context(extraction.id, document_id)
        template_id = context.get("template_id")
        output.append({"id": str(extraction.id), "document_id": str(extraction.document_id),
                       "schema_type": extraction.schema_type, "extracted_data": extraction.extracted_data,
                       "raw_extracted_data": context.get("raw_extracted_data", extraction.extracted_data),
                       "reviewed_data": extraction.extracted_data
                       if extraction.review_status in {"edited", "approved", "rejected"} else None,
                       "confidence": extraction.confidence, "review_status": extraction.review_status,
                       "created_at": extraction.created_at,
                       "provenance": context.get("provenance", {}),
                       "validation": context.get("validation", {}),
                       "template_id": str(template_id) if template_id else None,
                       "template_version": context.get("template_version"),
                       "template_snapshot": context.get("template_snapshot"),
                       "reviewer": context.get("reviewer"),
                       "reviewed_at": context.get("reviewed_at")})
    return output
