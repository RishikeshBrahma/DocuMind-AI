"""Database repository operations."""
from typing import Any
from datetime import datetime

from sqlalchemy import select, update, func
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.database.models import Document, Extraction, AuditLog


class DocumentRepository:
    """Repository for document operations."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_document(
        self, filename: str, file_path: str, file_size: int
    ) -> Document:
        """Create a new document record."""
        doc = Document(
            filename=filename,
            file_path=file_path,
            file_size=file_size,
        )
        self.db.add(doc)
        await self.db.flush()
        await self.db.refresh(doc)
        return doc

    async def get_document(self, document_id: int) -> Document | None:
        """Get a document by ID."""
        result = await self.db.execute(
            select(Document).where(Document.id == document_id)
        )
        return result.scalar_one_or_none()

    async def list_documents(self, document_ids: list[int] | None = None) -> list[Document]:
        """List documents, optionally constrained in SQL to an authorized ID set."""
        if document_ids == []:
            return []
        statement = select(Document)
        if document_ids is not None:
            statement = statement.where(Document.id.in_(document_ids))
        result = await self.db.execute(
            statement.order_by(Document.created_at.desc())
        )
        return list(result.scalars().all())

    async def update_status(
        self, document_id: int, status: str, progress: float = None
    ) -> None:
        """Update document status."""
        doc = await self.get_document(document_id)
        if doc:
            doc.status = status
            if progress is not None:
                doc.progress = progress
            doc.updated_at = datetime.utcnow()
            await self.db.flush()

    async def claim_processing(self, document_id: int) -> bool:
        """Atomically claim an uploaded or failed document for processing."""
        result = await self.db.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status.in_(["uploaded", "failed"]),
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
        processed_text: str,
        page_count: int,
        pdf_metadata: dict,
        errors: list[str],
    ) -> None:
        """Persist page-aware processing output using existing document columns."""
        metadata = dict(document.metadata_json or {})
        metadata["pdf_metadata"] = pdf_metadata
        metadata["pages"] = pages
        metadata["processing"] = {
            "status": "failed" if errors else "completed",
            "errors": errors,
        }
        document.metadata_json = metadata
        document.processed_text = processed_text
        document.page_count = page_count
        document.status = "failed" if errors else "completed"
        document.progress = 0.0 if errors else 1.0
        document.updated_at = datetime.utcnow()
        await self.db.flush()

    async def delete_document(self, document_id: int) -> bool:
        """Delete a document."""
        doc = await self.get_document(document_id)
        if not doc:
            return False
        await self.db.delete(doc)
        await self.db.flush()
        return True


class ExtractionRepository:
    """Repository for extraction operations."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def save_extraction(
        self, document_id: int, extracted_data: dict, schema_type: str = "default",
        *, template_id: int | None = None, template_version: int | None = None,
        template_snapshot: dict | None = None,
    ) -> Extraction:
        """Save extraction results."""
        extraction = Extraction(
            document_id=document_id,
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

    async def get_extractions(self, document_id: int) -> list[Extraction]:
        """Get all extractions for a document."""
        result = await self.db.execute(
            select(Extraction)
            .where(Extraction.document_id == document_id)
            .order_by(Extraction.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_latest_extraction(self, document_id: int) -> Extraction | None:
        """Get the most recent extraction for a document."""
        result = await self.db.execute(
            select(Extraction)
            .where(Extraction.document_id == document_id)
            .order_by(Extraction.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_latest_extractions(self, document_ids: list[int] | None = None) -> list[Extraction]:
        """Return the latest extraction for each document, optionally restricted by ID."""
        latest_ids = select(func.max(Extraction.id).label("latest_id")).group_by(Extraction.document_id)
        if document_ids is not None:
            if not document_ids:
                return []
            latest_ids = latest_ids.where(Extraction.document_id.in_(document_ids))
        result = await self.db.execute(
            select(Extraction).where(Extraction.id.in_(latest_ids)).order_by(Extraction.document_id)
        )
        return list(result.scalars().all())

    async def get_extraction_context(self, extraction_id: int, document_id: int) -> dict:
        """Load extraction provenance/validation from its associated audit entry."""
        result = await self.db.execute(
            select(AuditLog).where(AuditLog.document_id == document_id)
            .order_by(AuditLog.created_at.asc())
        )
        context = {}
        for log in result.scalars().all():
            details = log.details or {}
            if details.get("extraction_id") == extraction_id:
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
                if details.get("extraction_id") == extraction_id and log.action in {"approved", "rejected"}:
                    context["reviewer"] = log.reviewer
                    context["reviewed_at"] = details.get("reviewed_at") or log.created_at.isoformat()
                    context["review_status"] = log.action
        extraction = await self.db.get(Extraction, extraction_id)
        if extraction is not None:
            context["template_id"] = extraction.template_id
            context["template_version"] = extraction.template_version
            context["template_snapshot"] = extraction.template_snapshot
        return context

    async def update_review_status(
        self, extraction_id: int, status: str
    ) -> None:
        """Update the review status of an extraction."""
        result = await self.db.execute(
            select(Extraction).where(Extraction.id == extraction_id)
        )
        extraction = result.scalar_one_or_none()
        if extraction:
            extraction.review_status = status
            await self.db.flush()

    async def update_extracted_data(
        self, extraction_id: int, data: dict
    ) -> None:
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

    async def log_action(
        self,
        document_id: int,
        action: str,
        reviewer: str = "anonymous",
        details: dict | None = None,
    ) -> AuditLog:
        """Log a review action."""
        log = AuditLog(
            document_id=document_id,
            action=action,
            reviewer=reviewer,
            details=details,
        )
        self.db.add(log)
        await self.db.flush()
        return log

    async def get_trail(self, document_id: int) -> list[dict]:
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

    async def get_conflict_resolutions(self, document_ids: list[int] | None = None) -> dict[str, dict]:
        """Return decisions attached to the requested documents only."""
        statement = select(AuditLog).where(AuditLog.action == "conflict_resolved")
        if document_ids is not None:
            if not document_ids:
                return {}
            statement = statement.where(AuditLog.document_id.in_(document_ids))
        result = await self.db.execute(statement.order_by(AuditLog.created_at.asc()))
        resolutions = {}
        for log in result.scalars().all():
            details = log.details or {}
            conflict_id = details.get("conflict_id")
            if conflict_id:
                resolutions[conflict_id] = details
        return resolutions
