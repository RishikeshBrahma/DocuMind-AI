"""Database repository operations for the Supabase Postgres schema."""
from typing import Any

from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.database.models import AuditLog, Document, DocumentPage, Extraction


def _as_uuid_tuple(values) -> tuple[str, ...]:
    return tuple(str(value) for value in values if value)


class WorkspaceRepository:
    """Resolve workspace membership directly from Supabase Postgres."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_user_workspace_ids(self, user_id: str) -> set[str]:
        """Every workspace the caller belongs to (owner, admin, editor, ...)."""
        result = await self.db.execute(
            text("select workspace_id from public.workspace_members where user_id = :uid"),
            {"uid": user_id},
        )
        return {str(row[0]) for row in result.all() if row[0] is not None}

    async def get_personal_workspace_id(self, user_id: str) -> str | None:
        """The caller's personal workspace, created on signup by 0001."""
        result = await self.db.execute(
            text("select id from public.workspaces "
                 "where owner_id = :uid and kind = 'personal' limit 1"),
            {"uid": user_id},
        )
        row = result.first()
        return str(row[0]) if row and row[0] is not None else None

    async def is_member(self, user_id: str, workspace_id: str) -> bool:
        result = await self.db.execute(
            text("select 1 from public.workspace_members "
                 "where user_id = :uid and workspace_id = :wid limit 1"),
            {"uid": user_id, "wid": workspace_id},
        )
        return result.first() is not None


class DocumentRepository:
    """Repository for document operations."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_document(
        self, filename: str, *, workspace_id: str, owner_id: str,
        storage_path: str | None = None, size_bytes: int = 0,
        title: str = "", mime_type: str = "application/pdf",
    ) -> Document:
        """Create a new document owned by the caller in a resolved workspace.

        ``workspace_id`` is required by the schema (every user has a personal
        workspace) and must already have been validated as one the caller belongs
        to; this method does not re-check membership.
        """
        doc = Document(
            filename=filename,
            title=title or filename,
            workspace_id=workspace_id,
            owner_id=owner_id,
            storage_path=storage_path,
            size_bytes=size_bytes,
            mime_type=mime_type,
            status="queued",
        )
        self.db.add(doc)
        await self.db.flush()
        await self.db.refresh(doc)
        return doc

    async def get_document(
        self, document_id: str, *, owner_id: str | None = None,
        workspace_ids: frozenset[str] | set[str] | None = None,
    ) -> Document | None:
        """Get a document by ID, optionally restricted to a caller's tenant scope.

        A document is visible when the caller owns it or it belongs to one of the
        caller's workspaces. ``owner_id=None`` is fully unscoped and reserved for
        trusted internal/maintenance code (index building, processing).
        """
        query = select(Document).where(Document.id == document_id)
        if owner_id is not None:
            if workspace_ids:
                query = query.where(or_(
                    Document.owner_id == owner_id,
                    Document.workspace_id.in_(_as_uuid_tuple(workspace_ids)),
                ))
            else:
                query = query.where(Document.owner_id == owner_id)
        result = await self.db.execute(query)
        return result.scalar_one_or_none()

    async def list_documents(
        self, *, owner_id: str | None = None,
        workspace_ids: frozenset[str] | set[str] | None = None,
        document_ids: list[str] | None = None,
    ) -> list[Document]:
        """List documents within the caller's tenant scope (own + shared workspaces),
        optionally constrained in SQL to an explicit ID set."""
        if document_ids is not None and not document_ids:
            return []
        query = select(Document)
        if document_ids is not None:
            query = query.where(Document.id.in_(_as_uuid_tuple(document_ids)))
        if owner_id is not None:
            if workspace_ids:
                query = query.where(or_(
                    Document.owner_id == owner_id,
                    Document.workspace_id.in_(_as_uuid_tuple(workspace_ids)),
                ))
            else:
                query = query.where(Document.owner_id == owner_id)
        result = await self.db.execute(query.order_by(Document.created_at.desc()))
        return list(result.scalars().all())

    async def update_status(self, document_id: str, status: str, progress: float = None) -> None:
        """Update document status."""
        doc = await self.get_document(document_id)
        if doc:
            doc.status = status
            if progress is not None:
                doc.progress = progress
            await self.db.flush()

    async def claim_processing(self, document_id: str) -> bool:
        """Atomically claim a queued or failed document for processing."""
        result = await self.db.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status.in_(["queued", "failed"]),
            )
            .values(status="processing", progress=0.05)
        )
        await self.db.flush()
        return result.rowcount == 1

    async def save_processing_result(
        self,
        document: Document,
        *,
        pages: list[dict],
        page_count: int,
        pdf_metadata: dict,
        errors: list[str],
    ) -> None:
        """Persist page-aware processing output to document_pages + metadata."""
        metadata = dict(document.doc_metadata or {})
        metadata["pdf_metadata"] = pdf_metadata
        metadata["pages"] = pages
        metadata["processing"] = {
            "status": "failed" if errors else "completed",
            "errors": errors,
        }
        document.doc_metadata = metadata
        document.page_count = page_count
        document.status = "failed" if errors else "completed"
        document.progress = 0.0 if errors else 1.0
        document.error = errors[0] if errors else None

        # Rewrite canonical page rows idempotently (retry-safe).
        await self.db.execute(delete(DocumentPage).where(DocumentPage.document_id == document.id))
        for index, page in enumerate(pages):
            page_number = page.get("page_number", index + 1)
            self.db.add(DocumentPage(
                document_id=document.id,
                page_number=page_number,
                text=str(page.get("text", "")),
                is_ocr=page.get("extraction_method") == "tesseract",
                doc_metadata={
                    "tables": page.get("tables", []),
                    "table_text": page.get("table_text", ""),
                    "processing_errors": page.get("processing_errors", []),
                },
            ))
        await self.db.flush()

    async def set_storage_path(self, document_id: str, storage_path: str) -> None:
        doc = await self.get_document(document_id)
        if doc:
            doc.storage_path = storage_path
            await self.db.flush()

    async def delete_document(self, document_id: str, *, owner_id: str | None = None) -> bool:
        """Delete a document, optionally restricted to a single owner."""
        doc = await self.get_document(document_id, owner_id=owner_id)
        if not doc:
            return False
        await self.db.delete(doc)
        await self.db.flush()
        return True


class ExtractionRepository:
    """Repository for extraction operations."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def _workspace_for_document(self, document_id: str) -> str | None:
        result = await self.db.execute(
            select(Document.workspace_id).where(Document.id == document_id)
        )
        row = result.first()
        return str(row[0]) if row and row[0] is not None else None

    async def save_extraction(
        self, document_id: str, extracted_data: dict, schema_type: str = "default",
        *, workspace_id: str | None = None, template_id: str | None = None,
        template_version: int | None = None, template_snapshot: dict | None = None,
    ) -> Extraction:
        """Save extraction results."""
        if workspace_id is None:
            workspace_id = await self._workspace_for_document(document_id)
        extraction = Extraction(
            document_id=document_id,
            workspace_id=workspace_id,
            extracted_data=extracted_data,
            schema_type=schema_type,
            template_id=template_id,
            template_version=template_version,
            template_snapshot=template_snapshot,
        )
        self.db.add(extraction)
        await self.db.flush()
        await self.db.refresh(extraction)
        return extraction

    async def get_extractions(self, document_id: str) -> list[Extraction]:
        """Get all extractions for a document."""
        result = await self.db.execute(
            select(Extraction)
            .where(Extraction.document_id == document_id)
            .order_by(Extraction.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_latest_extraction(self, document_id: str) -> Extraction | None:
        """Get the most recent extraction for a document."""
        result = await self.db.execute(
            select(Extraction)
            .where(Extraction.document_id == document_id)
            .order_by(Extraction.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_latest_extractions(
        self, document_ids: list[str] | None = None, *, owner_id: str | None = None,
        workspace_ids: frozenset[str] | set[str] | None = None,
    ) -> list[Extraction]:
        """Return the latest extraction per document, optionally scoped by tenant."""
        # UUID ids carry no order (and Postgres has no max(uuid)), so pick the
        # newest row per document by created_at with DISTINCT ON.
        latest = (
            select(Extraction)
            .distinct(Extraction.document_id)
            .order_by(Extraction.document_id, Extraction.created_at.desc())
        )
        if owner_id is not None:
            latest = latest.join(Document, Extraction.document_id == Document.id)
            if workspace_ids:
                latest = latest.where(or_(
                    Document.owner_id == owner_id,
                    Document.workspace_id.in_(_as_uuid_tuple(workspace_ids)),
                ))
            else:
                latest = latest.where(Document.owner_id == owner_id)
        if document_ids is not None:
            if not document_ids:
                return []
            latest = latest.where(Extraction.document_id.in_(_as_uuid_tuple(document_ids)))
        result = await self.db.execute(latest)
        return sorted(result.scalars().all(), key=lambda extraction: extraction.created_at)

    async def get_extraction_context(self, extraction_id: str, document_id: str) -> dict:
        """Load extraction provenance/validation from its associated audit entries."""
        result = await self.db.execute(
            select(AuditLog).where(AuditLog.document_id == document_id)
            .order_by(AuditLog.created_at.asc())
        )
        context = {}
        for log in result.scalars().all():
            details = log.details or {}
            if str(details.get("extraction_id")) == str(extraction_id):
                if log.action == "extraction_created":
                    context = {"raw_extracted_data": details.get("raw_data", {}),
                               "provenance": details.get("provenance", {}),
                               "validation": details.get("validation", {})}
                elif log.action == "edited" and "provenance" in details:
                    context["provenance"] = details["provenance"]
                    context["validation"] = details.get("validation", context.get("validation", {}))
                    context["reviewer"] = log.reviewer
                    context["reviewed_at"] = log.created_at.isoformat()
                    context["review_status"] = "edited"
                if str(details.get("extraction_id")) == str(extraction_id) and log.action in {"approved", "rejected"}:
                    context["reviewer"] = log.reviewer
                    context["reviewed_at"] = details.get("reviewed_at") or log.created_at.isoformat()
                    context["review_status"] = log.action
        extraction = await self.db.get(Extraction, extraction_id)
        if extraction is not None:
            context["template_id"] = extraction.template_id
            context["template_version"] = extraction.template_version
            context["template_snapshot"] = extraction.template_snapshot
        return context

    async def update_review_status(self, extraction_id: str, status: str) -> None:
        """Update the review status of an extraction."""
        result = await self.db.execute(
            select(Extraction).where(Extraction.id == extraction_id)
        )
        extraction = result.scalar_one_or_none()
        if extraction:
            extraction.review_status = status
            await self.db.flush()

    async def update_extracted_data(self, extraction_id: str, data: dict) -> None:
        """Update the extracted data."""
        result = await self.db.execute(
            select(Extraction).where(Extraction.id == extraction_id)
        )
        extraction = result.scalar_one_or_none()
        if extraction:
            extraction.extracted_data = data
            await self.db.flush()


class AuditRepository:
    """Repository for audit log operations."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def _workspace_for_document(self, document_id: str) -> str | None:
        result = await self.db.execute(
            select(Document.workspace_id).where(Document.id == document_id)
        )
        row = result.first()
        return str(row[0]) if row and row[0] is not None else None

    async def log_action(
        self, document_id: str, action: str, reviewer: str = "anonymous",
        details: dict | None = None, *, workspace_id: str | None = None,
    ) -> AuditLog:
        """Log a review action."""
        if workspace_id is None:
            workspace_id = await self._workspace_for_document(document_id)
        log = AuditLog(
            document_id=document_id,
            workspace_id=workspace_id,
            action=action,
            reviewer=reviewer,
            details=details,
        )
        self.db.add(log)
        await self.db.flush()
        return log

    async def get_trail(self, document_id: str) -> list[dict]:
        """Get audit trail for a document."""
        result = await self.db.execute(
            select(AuditLog)
            .where(AuditLog.document_id == document_id)
            .order_by(AuditLog.created_at.asc())
        )
        logs = result.scalars().all()
        return [
            {
                "action": log.action,
                "reviewer": log.reviewer,
                "details": log.details,
                "timestamp": str(log.created_at),
            }
            for log in logs
        ]

    async def get_conflict_resolutions(
        self, *, workspace_ids=None, document_ids: list[str] | None = None,
    ) -> dict[str, dict]:
        """Return the most recent explicit decision for every conflict ID."""
        query = select(AuditLog).where(AuditLog.action == "conflict_resolved").order_by(
            AuditLog.created_at.asc()
        )
        if workspace_ids:
            query = query.where(AuditLog.workspace_id.in_(_as_uuid_tuple(workspace_ids)))
        if document_ids is not None:
            if not document_ids:
                return {}
            query = query.where(AuditLog.document_id.in_(_as_uuid_tuple(document_ids)))
        result = await self.db.execute(query)
        resolutions = {}
        for log in result.scalars().all():
            details = log.details or {}
            conflict_id = details.get("conflict_id")
            if conflict_id:
                resolutions[conflict_id] = details
        return resolutions
