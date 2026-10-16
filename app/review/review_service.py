"""Human review service: approve, edit, reject, audit."""
from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.database.repositories import ExtractionRepository, AuditRepository


class ReviewService:
    """Service for human review of extracted data."""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.ext_repo = ExtractionRepository(db)
        self.audit_repo = AuditRepository(db)

    async def get_review_data(self, document_id: int) -> dict | None:
        """Get extraction data ready for review."""
        extraction = await self.ext_repo.get_latest_extraction(document_id)
        if not extraction:
            return None
        return {
            "document_id": document_id,
            "extraction_id": extraction.id,
            "extracted_data": extraction.extracted_data,
            "review_status": extraction.review_status,
            "created_at": str(extraction.created_at),
        }

    async def approve(self, document_id: int, reviewer: str = "anonymous") -> dict:
        """Approve extracted data."""
        extraction = await self.ext_repo.get_latest_extraction(document_id)
        if not extraction:
            raise ValueError(f"No extraction found for document {document_id}")

        await self.ext_repo.update_review_status(extraction.id, "approved")
        await self.audit_repo.log_action(
            document_id=document_id,
            action="approved",
            reviewer=reviewer,
        )
        logger.info(f"Document {document_id} approved by {reviewer}")
        return {"status": "approved", "document_id": document_id}

    async def reject(
        self, document_id: int, reason: str = "", reviewer: str = "anonymous"
    ) -> dict:
        """Reject extracted data."""
        extraction = await self.ext_repo.get_latest_extraction(document_id)
        if not extraction:
            raise ValueError(f"No extraction found for document {document_id}")

        await self.ext_repo.update_review_status(extraction.id, "rejected")
        await self.audit_repo.log_action(
            document_id=document_id,
            action="rejected",
            reviewer=reviewer,
            details={"reason": reason},
        )
        return {"status": "rejected", "document_id": document_id, "reason": reason}

    async def edit(
        self, document_id: int, edits: dict[str, Any], reviewer: str = "anonymous"
    ) -> dict:
        """Edit extracted data."""
        extraction = await self.ext_repo.get_latest_extraction(document_id)
        if not extraction:
            raise ValueError(f"No extraction found for document {document_id}")

        original_data = dict(extraction.extracted_data)
        updated_data = {**original_data, **edits}

        await self.ext_repo.update_extracted_data(extraction.id, updated_data)
        await self.ext_repo.update_review_status(extraction.id, "edited")
        await self.audit_repo.log_action(
            document_id=document_id,
            action="edited",
            reviewer=reviewer,
            details={"original": original_data, "edits": edits},
        )
        return {"status": "edited", "document_id": document_id, "updated_fields": list(edits.keys())}

    async def get_audit_trail(self, document_id: int) -> list[dict]:
        """Get the full audit trail for a document."""
        return await self.audit_repo.get_trail(document_id)
