"""Document upload and status endpoints."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import time
from uuid import uuid4
import difflib

from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, Request, Query
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import IntegrityError
from loguru import logger

from app.dependencies import get_db
from app.api.schemas.document import (
    DocumentResponse,
    DocumentListResponse,
    DocumentStatusResponse,
)
from app.database.repositories import DocumentRepository, ExtractionRepository
from app.config import settings
from app.services.document_processor import document_processor
from app.observability import get_request_id
from app.access import accessible_document_ids, require_document_access, require_document_edit, require_document_owner, require_role
from app.database.models import (
    AuditEvent, DocumentPermission, DocumentOwnership, User, Document,
    ComparisonHistory,
)
from app.security import get_current_user
from sqlalchemy import select
import fitz

router = APIRouter()


class ShareRequest(BaseModel):
    user_id: int
    permission: str = "viewer"


class LegacyOwnerAssignment(BaseModel):
    owner_id: int


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Store and synchronously process a PDF without invoking the LLM."""
    await require_role(db, request, "editor", action="upload_document")
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"PDF exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB upload limit.")
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    save_path = settings.UPLOAD_DIR / f"{uuid4().hex}.pdf"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(content)

    repo = DocumentRepository(db)
    persistence_started = time.perf_counter()
    try:
        document = await repo.create_document(
            filename=filename,
            file_path=str(save_path.resolve()),
            file_size=len(content),
        )
        document.owner_id = getattr(request.state, "user_id", None)
        document.logical_document_id = uuid4().hex
        document.content_hash = hashlib.sha256(content).hexdigest()
        document.is_current = True
        if document.owner_id is not None:
            db.add(DocumentOwnership(document_id=document.id, owner_id=document.owner_id,
                                     assignment_source="upload"))
    except Exception:
        save_path.unlink(missing_ok=True)
        raise
    logger.info(json.dumps({
        "event": "document_stage", "document_id": document.id,
        "stage": "database_record_creation",
        "request_id": get_request_id(),
        "latency_ms": round((time.perf_counter() - persistence_started) * 1000, 2),
    }, sort_keys=True, separators=(",", ":")))

    document = await document_processor.process_document(db, document.id)
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_uploaded", resource_type="document", resource_id=str(document.id), request_id=get_request_id(), metadata_json={"file_size": len(content), "status": document.status}))
    logger.info("Document uploaded and processed: {}", document.id)
    return document


@router.get("/legacy/unassigned")
async def list_unassigned_legacy_documents(request: Request, db: AsyncSession = Depends(get_db)):
    """Admin review queue for ownerless legacy records; exposes no file paths/content."""
    await require_role(db, request, "admin", action="list_unassigned_legacy_documents")
    rows = (await db.scalars(select(Document).where(
        Document.owner_id.is_(None),
        ~select(DocumentOwnership.document_id).where(DocumentOwnership.document_id == Document.id).exists(),
    ).order_by(Document.id))).all()
    return {"documents": [{
        "id": item.id, "filename": item.filename, "status": item.status,
        "file_size": item.file_size, "created_at": item.created_at.isoformat() if item.created_at else None,
    } for item in rows]}


@router.post("/legacy/{document_id}/assign-owner")
async def assign_legacy_document_owner(
    document_id: int, body: LegacyOwnerAssignment, request: Request,
    db: AsyncSession = Depends(get_db), admin: User = Depends(get_current_user),
):
    await require_role(db, request, "admin", action="assign_legacy_document_owner")
    document = await db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    existing = await db.get(DocumentOwnership, document_id)
    if existing is not None or document.owner_id is not None:
        raise HTTPException(status_code=409, detail="Document already has an assigned owner.")
    target = await db.get(User, body.owner_id)
    if target is None or not target.is_active:
        raise HTTPException(status_code=404, detail="Active owner account not found.")
    document.owner_id = target.id
    db.add(DocumentOwnership(document_id=document.id, owner_id=target.id, assigned_by=admin.id,
                             assignment_source="admin_legacy_assignment"))
    db.add(AuditEvent(user_id=admin.id, action="legacy_document_owner_assigned",
                      resource_type="document", resource_id=str(document.id),
                      request_id=get_request_id(), metadata_json={"owner_id": target.id}))
    return {"document_id": document.id, "owner_id": target.id, "assigned": True}


def _version_summary(item: Document) -> dict:
    return {
        "id": item.id, "logical_document_id": item.logical_document_id,
        "version_number": item.version_number, "is_current": item.is_current,
        "filename": item.filename, "file_size": item.file_size,
        "status": item.status, "page_count": item.page_count,
        "content_hash": item.content_hash,
        "created_at": item.created_at.isoformat() if item.created_at else None,
    }


async def _get_version_family(db: AsyncSession, parent: Document) -> list[Document]:
    if not parent.logical_document_id:
        return [parent]
    return list((await db.scalars(select(Document).where(
        Document.logical_document_id == parent.logical_document_id
    ).order_by(Document.version_number))).all())


@router.post("/{document_id}/versions", status_code=201)
async def create_document_version(
    document_id: int, request: Request, file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user),
):
    """Create a separate immutable PDF record; activate only after successful processing."""
    parent = await DocumentRepository(db).get_document(document_id)
    await require_document_owner(db, parent, request, action="create_document_version")
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"PDF exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB upload limit.")
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    family = await _get_version_family(db, parent)
    logical_id = parent.logical_document_id or f"legacy-{parent.id}"
    if parent.logical_document_id is None:
        parent.logical_document_id = logical_id
        parent.version_number = max(1, parent.version_number or 1)
    next_version = max((item.version_number or 1 for item in family), default=0) + 1
    save_path = settings.UPLOAD_DIR / f"{uuid4().hex}.pdf"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(content)
    try:
        document = Document(
            filename=filename, file_path=str(save_path.resolve()), file_size=len(content),
            status="uploaded", owner_id=parent.owner_id, logical_document_id=logical_id,
            version_number=next_version, content_hash=hashlib.sha256(content).hexdigest(),
            is_current=False,
        )
        db.add(document)
        await db.flush()
        owner_id = await db.scalar(select(DocumentOwnership.owner_id).where(DocumentOwnership.document_id == parent.id))
        owner_id = owner_id if owner_id is not None else parent.owner_id
        if owner_id is not None:
            document.owner_id = owner_id
            db.add(DocumentOwnership(document_id=document.id, owner_id=owner_id,
                                     assignment_source="document_version"))
        await db.flush()
    except IntegrityError as exc:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail="Another version was created concurrently; refresh the version list.") from exc
    except Exception:
        save_path.unlink(missing_ok=True)
        raise

    try:
        document = await document_processor.process_document(db, document.id)
    except Exception:
        document = await db.get(Document, document.id)
    if document and document.status == "completed":
        family = await _get_version_family(db, parent)
        for item in family:
            item.is_current = False
        await db.flush()
        document.is_current = True
        await db.flush()
        db.add(AuditEvent(user_id=user.id, action="document_version_activated",
                          resource_type="document_version", resource_id=str(document.id),
                          request_id=get_request_id(), metadata_json={"parent_document_id": document_id,
                                                                     "version_number": document.version_number}))
    db.add(AuditEvent(user_id=user.id, action="document_version_created",
                      resource_type="document_version", resource_id=str(document.id),
                      outcome="success" if document and document.status == "completed" else "failed",
                      request_id=get_request_id(), metadata_json={"parent_document_id": document_id,
                                                                 "version_number": document.version_number}))
    return _version_summary(document)


@router.get("/{document_id}/versions")
async def list_document_versions(document_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    parent = await db.get(Document, document_id)
    await require_document_access(db, parent, request, action="list_document_versions")
    versions = await _get_version_family(db, parent)
    for item in versions:
        await require_document_access(db, item, request, action="list_document_versions")
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_versions_listed",
                      resource_type="document", resource_id=str(document_id), request_id=get_request_id()))
    return {"logical_document_id": parent.logical_document_id, "versions": [_version_summary(item) for item in versions]}


async def _authorized_family_version(db, parent: Document, version_id: int, request) -> Document:
    version = await db.get(Document, version_id)
    if version is None:
        raise HTTPException(status_code=404, detail="Document version not found.")
    same_family = (version.id == parent.id or bool(parent.logical_document_id and
                   version.logical_document_id == parent.logical_document_id))
    if not same_family:
        raise HTTPException(status_code=404, detail="Document version not found.")
    await require_document_access(db, version, request, action="read_document_version")
    return version


@router.get("/{document_id}/versions/{version_id}")
async def get_document_version(document_id: int, version_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    parent = await db.get(Document, document_id)
    await require_document_access(db, parent, request, action="read_document_version")
    version = await _authorized_family_version(db, parent, version_id, request)
    extraction = await ExtractionRepository(db).get_latest_extraction(version.id)
    context = await ExtractionRepository(db).get_extraction_context(extraction.id, version.id) if extraction else {}
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_version_viewed",
                      resource_type="document_version", resource_id=str(version.id), request_id=get_request_id()))
    return {**_version_summary(version), "metadata": version.metadata_json or {},
            "processed_text": version.processed_text,
            "extraction": extraction.extracted_data if extraction else None,
            "citations": context.get("provenance", {})}


@router.get("/{document_id}/versions/{version_id}/file")
async def get_document_version_file(document_id: int, version_id: int, request: Request, db: AsyncSession = Depends(get_db)):
    parent = await db.get(Document, document_id)
    await require_document_access(db, parent, request, action="download_document_version")
    version = await _authorized_family_version(db, parent, version_id, request)
    path = Path(version.file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The original PDF is unavailable.")
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_version_downloaded",
                      resource_type="document_version", resource_id=str(version.id), request_id=get_request_id()))
    return FileResponse(path, media_type="application/pdf", filename=version.filename,
                        headers={"X-Content-Type-Options": "nosniff"})


@router.post("/{document_id}/versions/{version_id}/activate")
async def activate_document_version(document_id: int, version_id: int, request: Request,
                                    db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user)):
    parent = await db.get(Document, document_id)
    await require_document_owner(db, parent, request, action="activate_document_version")
    version = await _authorized_family_version(db, parent, version_id, request)
    if version.status != "completed":
        raise HTTPException(status_code=409, detail="Only a successfully processed version can be activated.")
    family = await _get_version_family(db, parent)
    for item in family:
        item.is_current = False
    await db.flush()
    version.is_current = True
    await db.flush()
    db.add(AuditEvent(user_id=user.id, action="document_version_activated",
                      resource_type="document_version", resource_id=str(version.id), request_id=get_request_id(),
                      metadata_json={"parent_document_id": document_id, "version_number": version.version_number}))
    return _version_summary(version)


async def _compare_document_version_records(
    document_id: int, version_a: int, version_b: int, request: Request,
    db: AsyncSession, *, persist: bool,
):
    parent = await db.get(Document, document_id)
    await require_document_access(db, parent, request, action="compare_document_versions")
    first = await _authorized_family_version(db, parent, version_a, request)
    second = await _authorized_family_version(db, parent, version_b, request)
    if first.id == second.id:
        raise HTTPException(status_code=400, detail="Choose two different versions.")
    diff = "\n".join(difflib.unified_diff(
        (first.processed_text or "").splitlines(), (second.processed_text or "").splitlines(),
        fromfile=f"version-{first.version_number}", tofile=f"version-{second.version_number}", n=2,
    ))[:20000]
    from app.rag.semantic_comparison import compare_document_versions
    semantic = compare_document_versions(first, second)
    result = {"document_id": document_id, "from": _version_summary(first), "to": _version_summary(second),
              "text_diff": diff, "truncated": len(diff) == 20000,
              "semantic_comparison": semantic}
    history = None
    if persist:
        history = ComparisonHistory(
            owner_id=getattr(request.state, "user_id", None),
            comparison_type="versions",
            title=f"{first.filename}: v{first.version_number} → v{second.version_number}"[:255],
            source_document_ids=[first.id, second.id],
            source_versions=[_version_summary(first), _version_summary(second)],
            result_json=result,
            request_id=get_request_id(),
        )
        db.add(history)
        await db.flush()
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_versions_compared",
                      resource_type="document", resource_id=str(document_id), request_id=get_request_id(),
                      metadata_json={"version_ids": [first.id, second.id]}))
    if history is not None:
        db.add(AuditEvent(
            user_id=getattr(request.state, "user_id", None), action="comparison_saved",
            resource_type="comparison", resource_id=str(history.id), request_id=get_request_id(),
            metadata_json={"comparison_type": "versions", "source_count": 2},
        ))
        return {**result, "comparison_id": history.id}
    return result


@router.get("/{document_id}/versions/{version_a}/compare/{version_b}")
async def compare_document_versions(document_id: int, version_a: int, version_b: int,
                                    request: Request, db: AsyncSession = Depends(get_db)):
    """Read-only diff for two authorized versions."""
    return await _compare_document_version_records(
        document_id, version_a, version_b, request, db, persist=False
    )


@router.post("/{document_id}/versions/{version_a}/compare/{version_b}")
async def save_document_version_comparison(document_id: int, version_a: int, version_b: int,
                                           request: Request, db: AsyncSession = Depends(get_db)):
    """Persist an authorized version diff with immutable version references."""
    return await _compare_document_version_records(
        document_id, version_a, version_b, request, db, persist=True
    )


@router.get("/", response_model=DocumentListResponse)
async def list_documents(request: Request, db: AsyncSession = Depends(get_db)):
    """List all uploaded documents."""
    repo = DocumentRepository(db)
    allowed_ids = await accessible_document_ids(
        db, getattr(request.state, "user_id", None), getattr(request.state, "user_role", None)
    )
    documents = await repo.list_documents(allowed_ids)
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    request: Request,
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get document details by ID."""
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_access(db, document, request)
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_viewed", resource_type="document", resource_id=str(document_id), request_id=get_request_id(), metadata_json={"view": "metadata"}))
    return document


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    request: Request,
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Get the processing status of a document."""
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_access(db, document, request)
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_status_viewed", resource_type="document", resource_id=str(document_id), request_id=get_request_id()))
    return DocumentStatusResponse(
        document_id=document_id,
        status=document.status,
        progress=document.progress,
        processing_error=document.processing_error,
    )


@router.delete("/{document_id}")
async def delete_document(
    request: Request,
    document_id: int,
    db: AsyncSession = Depends(get_db),
):
    """Delete a document and its associated data."""
    repo = DocumentRepository(db)
    document = await repo.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_edit(db, document, request, action="delete")
    if document.logical_document_id:
        has_siblings = await db.scalar(select(Document.id).where(
            Document.logical_document_id == document.logical_document_id,
            Document.id != document.id,
        ).limit(1))
        if has_siblings is not None:
            raise HTTPException(status_code=409, detail="Version history is retained; deleting individual versions is not supported.")
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_deleted", resource_type="document", resource_id=str(document_id)))
    await repo.delete_document(document_id)
    return {"message": "Document deleted successfully."}


@router.get("/{document_id}/preview")
async def preview_document(
    document_id: int, request: Request, page: int = Query(default=1, ge=1),
    db: AsyncSession = Depends(get_db),
):
    """Serve a private PDF inline; the page fragment opens the requested location."""
    document = await DocumentRepository(db).get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_access(db, document, request)
    path = Path(document.file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The original PDF is unavailable.")
    if document.page_count and page > document.page_count:
        raise HTTPException(status_code=416, detail="Requested page is outside the document.")
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="document_previewed", resource_type="document", resource_id=str(document_id), request_id=get_request_id(), metadata_json={"page": page}))
    return FileResponse(
        path, media_type="application/pdf", filename=document.filename,
        content_disposition_type="inline",
        headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline';", "X-Content-Type-Options": "nosniff"},
    )


@router.get("/{document_id}/citations/{source_id}/preview")
async def preview_cited_passage(
    document_id: int, source_id: str, request: Request,
    page: int = Query(default=1, ge=1), source_type: str = Query(default="text"),
    db: AsyncSession = Depends(get_db),
):
    """Open an authorized source version at a cited page, annotating only exact matches."""
    document = await DocumentRepository(db).get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_access(db, document, request, action="open_citation_source")
    path = Path(document.file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The original PDF is unavailable.")
    if source_type not in {"text", "table"}:
        raise HTTPException(status_code=422, detail="source_type must be text or table.")

    passage_text = ""
    if source_id != "page":
        pages = (document.metadata_json or {}).get("pages") or []
        page_record = next((item for item in pages if item.get("page_number") == page), None)
        if page_record is None:
            raise HTTPException(status_code=404, detail="Citation source is unavailable.")
        if source_type == "text":
            page_text = page_record.get("text", "")
        else:
            page_text = page_record.get("table_text", "")
        if isinstance(page_text, str) and page_text:
            from app.rag.chunker import TextChunker
            chunks = TextChunker().chunk_pages(
                {page: page_text}, document_id=document.id,
                filename=document.filename, source_type=source_type,
            )
            passage = next((item for item in chunks if item.get("chunk_id") == source_id), None)
            if passage is None:
                raise HTTPException(status_code=404, detail="Citation source is unavailable.")
            passage_text = passage["text"]

    highlighted = False
    try:
        with fitz.open(path) as pdf:
            if page > len(pdf):
                raise HTTPException(status_code=416, detail="Requested page is outside the document.")
            pdf_page = pdf[page - 1]
            if passage_text and source_type == "text":
                search_text = passage_text[:180].strip()
                quads = pdf_page.search_for(search_text, quads=True) if search_text else []
                # One spatial run may span multiple lines; separate occurrences
                # on the page are ambiguous and deliberately use text fallback.
                ordered = sorted(quads, key=lambda quad: (quad.rect.y0, quad.rect.x0))
                groups: list[list] = []
                for quad in ordered:
                    rect = quad.rect
                    previous = groups[-1][-1].rect if groups else None
                    same_line_continuation = bool(
                        previous
                        and abs(rect.y0 - previous.y0) <= 1.5
                        and rect.x0 <= previous.x1 + 3
                        and rect.x1 >= previous.x0
                    )
                    next_wrapped_line = bool(
                        previous
                        and 0 <= rect.y0 - previous.y1 <= 3.5
                        and rect.x0 <= previous.x1 + 3
                    )
                    if groups and (same_line_continuation or next_wrapped_line):
                        groups[-1].append(quad)
                    else:
                        groups.append([quad])
                if len(groups) == 1:
                    annotation = pdf_page.add_highlight_annot(groups[0])
                    annotation.update()
                    highlighted = True
            output = BytesIO()
            pdf.save(output, garbage=0, deflate=False)
            payload = output.getvalue()
    except HTTPException:
        raise
    except Exception as exc:
        logger.info("Citation PDF annotation unavailable for document {} ({})", document_id, type(exc).__name__)
        payload = path.read_bytes()

    db.add(AuditEvent(
        user_id=getattr(request.state, "user_id", None), action="citation_source_opened",
        resource_type="document_version", resource_id=str(document_id),
        request_id=get_request_id(), metadata_json={"page": page, "highlighted": highlighted},
    ))
    return StreamingResponse(
        iter([payload]), media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{Path(document.filename).name}"',
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline';",
            "X-Content-Type-Options": "nosniff",
            "X-Citation-Highlight": "applied" if highlighted else "unavailable",
        },
    )


@router.post("/{document_id}/permissions")
async def share_document(
    document_id: int, body: ShareRequest, request: Request,
    db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user),
):
    document = await DocumentRepository(db).get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_owner(db, document, request, action="share_document")
    if body.permission not in {"viewer", "editor"}:
        raise HTTPException(status_code=422, detail="permission must be viewer or editor.")
    target = await db.get(User, body.user_id)
    if target is None or not target.is_active:
        raise HTTPException(status_code=404, detail="User not found.")
    if body.permission == "editor" and target.role != "editor" and target.role != "admin":
        raise HTTPException(status_code=422, detail="Editor access requires an editor account role.")
    grant = await db.scalar(select(DocumentPermission).where(
        DocumentPermission.document_id == document_id, DocumentPermission.user_id == body.user_id
    ))
    if grant is None:
        grant = DocumentPermission(document_id=document_id, user_id=body.user_id, granted_by=user.id)
        db.add(grant)
    grant.permission = body.permission
    db.add(AuditEvent(user_id=user.id, action="document_permission_granted", resource_type="document", resource_id=str(document_id), metadata_json={"target_user_id": body.user_id, "permission": body.permission}))
    return {"document_id": document_id, "user_id": body.user_id, "permission": body.permission}


@router.delete("/{document_id}/permissions/{target_user_id}")
async def revoke_document_access(
    document_id: int, target_user_id: int, request: Request,
    db: AsyncSession = Depends(get_db), user: User = Depends(get_current_user),
):
    document = await DocumentRepository(db).get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    await require_document_owner(db, document, request, action="revoke_document_access")
    family_ids = select(Document.id).where(Document.id == document_id)
    if document.logical_document_id:
        family_ids = select(Document.id).where(Document.logical_document_id == document.logical_document_id)
    grants = list((await db.scalars(select(DocumentPermission).where(
        DocumentPermission.document_id.in_(family_ids), DocumentPermission.user_id == target_user_id
    ))).all())
    if not grants:
        raise HTTPException(status_code=404, detail="Document permission not found.")
    for grant in grants:
        await db.delete(grant)
    db.add(AuditEvent(user_id=user.id, action="document_permission_revoked", resource_type="document", resource_id=str(document_id), metadata_json={"target_user_id": target_user_id}))
    return {"revoked": True}
