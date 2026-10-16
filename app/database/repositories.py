"""Database repository operations."""
from typing import Any
from datetime import datetime

from sqlalchemy import select, delete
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

    async def list_documents(self) -> list[Document]:
        """List all documents."""
        result = await self.db.execute(
            select(Document).order_by(Document.created_at.desc())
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
        self, document_id: int, extracted_data: dict, schema_type: str = "default"
    ) -> Extraction:
        """Save extraction results."""
        extraction = Extraction(
            document_id=document_id,
            extracted_data=extracted_data,
            schema_type=schema_type,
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
