"""Document upload, versioning, preview, and status endpoints."""
from pathlib import Path
from io import BytesIO
import difflib
import hashlib
import json
import time

import fitz
from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, Header, Query
from fastapi.responses import Response
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.dependencies import get_db
from app.config import settings
from app.core.security import CurrentUser, get_current_user
from app.api.access import (
    AccessScope,
    require_accessible_document,
    require_editable_document,
    require_owned_document,
    resolve_scope,
)
from app.api.schemas.document import (
    DocumentResponse,
    DocumentListResponse,
    DocumentStatusResponse,
)
from app.database.models import AuditEvent, ComparisonHistory, Document
from app.database.repositories import DocumentRepository, ExtractionRepository, WorkspaceRepository
from app.services import storage
from app.services.document_processor import document_processor
from app.observability import get_request_id

router = APIRouter()

_PDF_SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline';",
    "X-Content-Type-Options": "nosniff",
}


async def _read_pdf_upload(file: UploadFile) -> tuple[str, bytes]:
    """Validate the name, size limit, and PDF signature of an uploaded file."""
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"PDF exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB upload limit.",
        )
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")
    return filename, content


def _audit(db: AsyncSession, user: CurrentUser, action: str, resource_type: str,
           resource_id, *, outcome: str = "success", metadata: dict | None = None) -> None:
    db.add(AuditEvent(
        user_id=user.id, action=action, resource_type=resource_type,
        resource_id=str(resource_id), outcome=outcome, request_id=get_request_id(),
        metadata_json=metadata,
    ))


def _read_stored_pdf(document: Document) -> bytes:
    """Fetch the original PDF bytes from Supabase Storage (404 when unavailable)."""
    if not document.storage_path:
        raise HTTPException(status_code=404, detail="The original PDF is unavailable.")
    try:
        temp_path = storage.download_to_temp(document.storage_path)
    except storage.StorageError as exc:
        raise HTTPException(status_code=404, detail="The original PDF is unavailable.") from exc
    try:
        return temp_path.read_bytes()
    finally:
        temp_path.unlink(missing_ok=True)


def _pdf_response(payload: bytes, filename: str, *, inline: bool, extra_headers: dict | None = None):
    safe_name = Path(filename or "document.pdf").name.replace('"', "")
    disposition = "inline" if inline else "attachment"
    return Response(
        content=payload, media_type="application/pdf",
        headers={
            "Content-Disposition": f'{disposition}; filename="{safe_name}"',
            **_PDF_SECURITY_HEADERS,
            **(extra_headers or {}),
        },
    )


def _document_text(document: Document) -> str:
    """Rebuild the page-tagged processed text from the stored page records."""
    pages = (document.doc_metadata or {}).get("pages") or []
    blocks = []
    for page in pages:
        text = page.get("text") or ""
        table_text = page.get("table_text") or ""
        blocks.append(
            f"[Page {page.get('page_number')}]\n{text}" + (f"\n\n{table_text}" if table_text else "")
        )
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
    x_workspace_id: str | None = Header(default=None, alias="X-Workspace-Id"),
):
    """Store and synchronously process a PDF without invoking the LLM."""
    filename, content = await _read_pdf_upload(file)

    # Resolve the destination workspace from Postgres membership (never a trusted
    # header). A spoofed X-Workspace-Id the caller is not a member of is ignored
    # in favour of their personal workspace, so data can never be filed elsewhere.
    ws_repo = WorkspaceRepository(db)
    membership = await ws_repo.get_user_workspace_ids(user.id)
    workspace_id = x_workspace_id if (x_workspace_id and x_workspace_id in membership) else None
    if workspace_id is None:
        workspace_id = await ws_repo.get_personal_workspace_id(user.id)
    if workspace_id is None:
        raise HTTPException(
            status_code=503,
            detail="No workspace is available for this account; contact support.",
        )

    repo = DocumentRepository(db)
    persistence_started = time.perf_counter()
    document = await repo.create_document(
        filename=filename,
        workspace_id=workspace_id,
        owner_id=user.id,
        size_bytes=len(content),
        mime_type="application/pdf",
    )
    # Every upload starts a new logical document whose first version is current.
    document.logical_document_id = str(document.id)
    document.version_number = 1
    document.content_hash = hashlib.sha256(content).hexdigest()
    document.is_current = True
    await db.commit()
    logger.info(json.dumps({
        "event": "document_stage", "document_id": document.id,
        "stage": "database_record_creation",
        "request_id": get_request_id(),
        "latency_ms": round((time.perf_counter() - persistence_started) * 1000, 2),
    }, sort_keys=True, separators=(",", ":")))

    try:
        storage_path = storage.upload_pdf(workspace_id, document.id, filename, content)
    except storage.StorageError as exc:
        await repo.delete_document(document.id, owner_id=user.id)
        await db.commit()
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    await repo.set_storage_path(document.id, storage_path)
    await db.commit()
    await db.refresh(document)

    try:
        document = await document_processor.process_document(db, document.id)
    except Exception:
        storage.delete_object(storage_path)
        raise
    _audit(db, user, "document_uploaded", "document", document.id,
           metadata={"size_bytes": len(content), "status": document.status})
    logger.info("Document uploaded and processed: {}", document.id)
    return document


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------

def _version_summary(item: Document) -> dict:
    return {
        "id": item.id, "logical_document_id": item.logical_document_id,
        "version_number": item.version_number, "is_current": item.is_current,
        "filename": item.filename, "size_bytes": item.size_bytes,
        "status": item.status, "page_count": item.page_count,
        "content_hash": item.content_hash,
        "created_at": item.created_at.isoformat() if item.created_at else None,
    }


def _scope_filter(scope: AccessScope):
    if scope.workspace_ids:
        return or_(Document.owner_id == scope.owner_id,
                   Document.workspace_id.in_(tuple(scope.workspace_ids)))
    return Document.owner_id == scope.owner_id


async def _get_version_family(db: AsyncSession, parent: Document,
                              scope: AccessScope | None = None) -> list[Document]:
    """All revisions sharing the parent's logical id (optionally limited to a caller's scope)."""
    if not parent.logical_document_id:
        return [parent]
    query = select(Document).where(
        Document.logical_document_id == parent.logical_document_id,
        Document.workspace_id == parent.workspace_id,
    )
    if scope is not None:
        query = query.where(_scope_filter(scope))
    return list((await db.scalars(query.order_by(Document.version_number))).all())


async def _authorized_family_version(db: AsyncSession, parent: Document, version_id: str,
                                     user: CurrentUser) -> Document:
    """Load a version only when it is in the parent's family and the caller's scope."""
    scope = await resolve_scope(db, user)
    version = await DocumentRepository(db).get_document(
        version_id, owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
    same_family = version is not None and (
        version.id == parent.id
        or bool(parent.logical_document_id
                and version.logical_document_id == parent.logical_document_id
                and version.workspace_id == parent.workspace_id)
    )
    if not same_family:
        raise HTTPException(status_code=404, detail="Document version not found.")
    return version


async def _activate_version(db: AsyncSession, parent: Document, version: Document) -> None:
    # Clear the current flag first: a partial unique index allows only one
    # current revision per logical document.
    for item in await _get_version_family(db, parent):
        item.is_current = False
    await db.flush()
    version.is_current = True
    await db.flush()


@router.post("/{document_id}/versions", status_code=201)
async def create_document_version(
    document_id: str,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Create a separate immutable PDF record; activate only after successful processing."""
    parent = await require_editable_document(document_id, db, user)
    filename, content = await _read_pdf_upload(file)
    content_hash = hashlib.sha256(content).hexdigest()

    family = await _get_version_family(db, parent)
    duplicate = next((item for item in family if item.content_hash == content_hash), None)
    if duplicate is not None:
        raise HTTPException(
            status_code=409,
            detail=f"This PDF is identical to version {duplicate.version_number}.",
        )
    if parent.logical_document_id is None:
        parent.logical_document_id = str(parent.id)
        parent.version_number = max(1, parent.version_number or 1)
    next_version = max((item.version_number or 1 for item in family), default=0) + 1

    repo = DocumentRepository(db)
    try:
        document = Document(
            filename=filename, title=filename, workspace_id=parent.workspace_id,
            owner_id=parent.owner_id, size_bytes=len(content), mime_type="application/pdf",
            status="queued", logical_document_id=parent.logical_document_id,
            version_number=next_version, content_hash=content_hash, is_current=False,
        )
        db.add(document)
        await db.flush()
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Another version was created concurrently; refresh the version list.",
        ) from exc

    try:
        storage_path = storage.upload_pdf(document.workspace_id, document.id, filename, content)
    except storage.StorageError as exc:
        await repo.delete_document(document.id)
        await db.commit()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    await repo.set_storage_path(document.id, storage_path)
    await db.commit()

    version_id = document.id
    try:
        document = await document_processor.process_document(db, version_id)
    except Exception:
        await db.rollback()
        document = await repo.get_document(version_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document version not found.")

    metadata = {"parent_document_id": document_id, "version_number": document.version_number}
    if document.status == "completed":
        await _activate_version(db, parent, document)
        _audit(db, user, "document_version_activated", "document_version", document.id,
               metadata=metadata)
    _audit(db, user, "document_version_created", "document_version", document.id,
           outcome="success" if document.status == "completed" else "failed", metadata=metadata)
    return _version_summary(document)


@router.get("/{document_id}/versions")
async def list_document_versions(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    parent = await require_accessible_document(document_id, db, user)
    scope = await resolve_scope(db, user)
    versions = await _get_version_family(db, parent, scope)
    _audit(db, user, "document_versions_listed", "document", document_id)
    return {"logical_document_id": parent.logical_document_id,
            "versions": [_version_summary(item) for item in versions]}


@router.get("/{document_id}/versions/{version_id}")
async def get_document_version(
    document_id: str,
    version_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    parent = await require_accessible_document(document_id, db, user)
    version = await _authorized_family_version(db, parent, version_id, user)
    ext_repo = ExtractionRepository(db)
    extraction = await ext_repo.get_latest_extraction(version.id)
    context = await ext_repo.get_extraction_context(extraction.id, version.id) if extraction else {}
    _audit(db, user, "document_version_viewed", "document_version", version.id)
    return {**_version_summary(version), "metadata": version.doc_metadata or {},
            "processed_text": _document_text(version),
            "extraction": extraction.extracted_data if extraction else None,
            "citations": context.get("provenance", {})}


@router.get("/{document_id}/versions/{version_id}/file")
async def get_document_version_file(
    document_id: str,
    version_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    parent = await require_accessible_document(document_id, db, user)
    version = await _authorized_family_version(db, parent, version_id, user)
    payload = _read_stored_pdf(version)
    _audit(db, user, "document_version_downloaded", "document_version", version.id)
    return _pdf_response(payload, version.filename, inline=False)


@router.post("/{document_id}/versions/{version_id}/activate")
async def activate_document_version(
    document_id: str,
    version_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    parent = await require_editable_document(document_id, db, user)
    version = await _authorized_family_version(db, parent, version_id, user)
    if version.status != "completed":
        raise HTTPException(status_code=409, detail="Only a successfully processed version can be activated.")
    await _activate_version(db, parent, version)
    _audit(db, user, "document_version_activated", "document_version", version.id,
           metadata={"parent_document_id": document_id, "version_number": version.version_number})
    return _version_summary(version)


async def _compare_document_version_records(
    document_id: str, version_a: str, version_b: str, db: AsyncSession,
    user: CurrentUser, *, persist: bool,
):
    parent = await require_accessible_document(document_id, db, user)
    first = await _authorized_family_version(db, parent, version_a, user)
    second = await _authorized_family_version(db, parent, version_b, user)
    if first.id == second.id:
        raise HTTPException(status_code=400, detail="Choose two different versions.")
    diff = "\n".join(difflib.unified_diff(
        _document_text(first).splitlines(), _document_text(second).splitlines(),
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
            owner_id=user.id,
            workspace_id=parent.workspace_id,
            comparison_type="versions",
            title=f"{first.filename}: v{first.version_number} → v{second.version_number}"[:255],
            source_document_ids=[first.id, second.id],
            source_versions=[_version_summary(first), _version_summary(second)],
            result_json=result,
            request_id=get_request_id(),
        )
        db.add(history)
        await db.flush()
    _audit(db, user, "document_versions_compared", "document", document_id,
           metadata={"version_ids": [first.id, second.id]})
    if history is not None:
        _audit(db, user, "comparison_saved", "comparison", history.id,
               metadata={"comparison_type": "versions", "source_count": 2})
        return {**result, "comparison_id": history.id}
    return result


@router.get("/{document_id}/versions/{version_a}/compare/{version_b}")
async def compare_document_versions(
    document_id: str,
    version_a: str,
    version_b: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Read-only diff for two authorized versions."""
    return await _compare_document_version_records(
        document_id, version_a, version_b, db, user, persist=False
    )


@router.post("/{document_id}/versions/{version_a}/compare/{version_b}")
async def save_document_version_comparison(
    document_id: str,
    version_a: str,
    version_b: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Persist an authorized version diff with immutable version references."""
    return await _compare_document_version_records(
        document_id, version_a, version_b, db, user, persist=True
    )


# ---------------------------------------------------------------------------
# Listing, status, and deletion
# ---------------------------------------------------------------------------

@router.get("/", response_model=DocumentListResponse)
async def list_documents(
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """List only the documents owned by, or shared within the caller's workspaces."""
    scope = await resolve_scope(db, user)
    repo = DocumentRepository(db)
    documents = await repo.list_documents(owner_id=scope.owner_id, workspace_ids=scope.workspace_ids)
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Get document details by ID, scoped to the caller's access (own + workspaces)."""
    document = await require_accessible_document(document_id, db, user)
    _audit(db, user, "document_viewed", "document", document_id, metadata={"view": "metadata"})
    return document


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Get the processing status of a document in the caller's access scope."""
    document = await require_accessible_document(document_id, db, user)
    _audit(db, user, "document_status_viewed", "document", document_id)
    return DocumentStatusResponse(
        document_id=document_id,
        status=document.status,
        progress=document.progress,
        processing_error=document.processing_error,
    )


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Delete a document the caller owns, its stored object, and its data."""
    document = await require_owned_document(document_id, db, user)
    if document.logical_document_id:
        has_siblings = await db.scalar(select(Document.id).where(
            Document.logical_document_id == document.logical_document_id,
            Document.workspace_id == document.workspace_id,
            Document.id != document.id,
        ).limit(1))
        if has_siblings is not None:
            raise HTTPException(
                status_code=409,
                detail="Version history is retained; deleting individual versions is not supported.",
            )
    storage_path = document.storage_path
    repo = DocumentRepository(db)
    success = await repo.delete_document(document_id, owner_id=user.id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found.")
    _audit(db, user, "document_deleted", "document", document_id)
    await db.commit()
    storage.delete_object(storage_path)
    return {"message": "Document deleted successfully."}


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------

@router.get("/{document_id}/preview")
async def preview_document(
    document_id: str,
    page: int = Query(default=1, ge=1),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Serve a private PDF inline; the page fragment opens the requested location."""
    document = await require_accessible_document(document_id, db, user)
    if document.page_count and page > document.page_count:
        raise HTTPException(status_code=416, detail="Requested page is outside the document.")
    payload = _read_stored_pdf(document)
    _audit(db, user, "document_previewed", "document", document_id, metadata={"page": page})
    return _pdf_response(payload, document.filename, inline=True)


def _highlight_passage(payload: bytes, page: int, passage_text: str, source_type: str,
                       document_id: str) -> tuple[bytes, bool]:
    """Annotate one unambiguous exact match of a cited passage on its page."""
    highlighted = False
    try:
        with fitz.open(stream=payload, filetype="pdf") as pdf:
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
            return output.getvalue(), highlighted
    except HTTPException:
        raise
    except Exception as exc:
        logger.info("Citation PDF annotation unavailable for document {} ({})", document_id, type(exc).__name__)
        return payload, False


@router.get("/{document_id}/citations/{source_id}/preview")
async def preview_cited_passage(
    document_id: str,
    source_id: str,
    page: int = Query(default=1, ge=1),
    source_type: str = Query(default="text"),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Open an authorized source version at a cited page, annotating only exact matches."""
    document = await require_accessible_document(document_id, db, user)
    if source_type not in {"text", "table"}:
        raise HTTPException(status_code=422, detail="source_type must be text or table.")

    passage_text = ""
    if source_id != "page":
        pages = (document.doc_metadata or {}).get("pages") or []
        page_record = next((item for item in pages if item.get("page_number") == page), None)
        if page_record is None:
            raise HTTPException(status_code=404, detail="Citation source is unavailable.")
        page_text = page_record.get("text" if source_type == "text" else "table_text", "")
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

    original = _read_stored_pdf(document)
    payload, highlighted = _highlight_passage(original, page, passage_text, source_type, document_id)
    _audit(db, user, "citation_source_opened", "document_version", document_id,
           metadata={"page": page, "highlighted": highlighted})
    return _pdf_response(
        payload, document.filename, inline=True,
        extra_headers={"X-Citation-Highlight": "applied" if highlighted else "unavailable"},
    )
