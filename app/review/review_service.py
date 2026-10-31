"""Human review service: approve, edit, reject, audit."""
from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.database.repositories import ExtractionRepository, AuditRepository, DocumentRepository
from app.ai.evidence import build_provenance
from app.validation.schema_validator import SchemaValidator
from app.validation.data_quality import DataQualityChecker


class ReviewService:
    """Service for human review of extracted data."""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.ext_repo = ExtractionRepository(db)
        self.audit_repo = AuditRepository(db)

    async def get_review_data(self, document_id: str) -> dict | None:
        """Get extraction data ready for review."""
        extraction = await self.ext_repo.get_latest_extraction(document_id)
        if not extraction:
            return None
        context = await self.ext_repo.get_extraction_context(extraction.id, document_id)
        return {
            "document_id": document_id,
            "extraction_id": extraction.id,
            "extracted_data": extraction.extracted_data,
            "raw_extracted_data": context.get("raw_extracted_data", extraction.extracted_data),
            "reviewed_data": extraction.extracted_data
            if extraction.review_status in {"edited", "approved", "rejected"} else None,
            "provenance": context.get("provenance", {}),
            "validation": context.get("validation", {}),
            "review_status": extraction.review_status,
            "created_at": str(extraction.created_at),
            "reviewer": context.get("reviewer"),
            "reviewed_at": context.get("reviewed_at"),
        }

    async def approve(self, document_id: str, reviewer: str = "anonymous") -> dict:
        """Approve extracted data."""
        extraction = await self.ext_repo.get_latest_extraction(document_id)
        if not extraction:
            raise ValueError(f"No extraction found for document {document_id}")

        await self.ext_repo.update_review_status(extraction.id, "approved")
        await self.audit_repo.log_action(
            document_id=document_id,
            action="approved",
            reviewer=reviewer,
            details={"extraction_id": extraction.id, "reviewed_at": datetime.utcnow().isoformat()},
        )
        logger.info(f"Document {document_id} approved by {reviewer}")
        return {"status": "approved", "document_id": document_id}

    async def reject(
        self, document_id: str, reason: str = "", reviewer: str = "anonymous"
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
            details={"reason": reason, "extraction_id": extraction.id,
                     "reviewed_at": datetime.utcnow().isoformat()},
        )
        return {"status": "rejected", "document_id": document_id, "reason": reason}

    async def edit(
        self, document_id: str, edits: dict[str, Any], reviewer: str = "anonymous"
    ) -> dict:
        """Edit extracted data."""
        extraction = await self.ext_repo.get_latest_extraction(document_id)
        if not extraction:
            raise ValueError(f"No extraction found for document {document_id}")

        original_data = dict(extraction.extracted_data)
        updated_data = {**original_data, **edits}
        context = await self.ext_repo.get_extraction_context(extraction.id, document_id)
        document = await DocumentRepository(self.db).get_document(document_id)
        provenance = {field: dict(item) for field, item in context.get("provenance", {}).items()}
        verified_edits = build_provenance(edits, {}, document) if document else {}
        for field, checked in verified_edits.items():
            original = provenance.get(field)
            if original is None:
                original = {
                    "raw_value": None, "normalized_value": None,
                    "source_document_id": document_id,
                    "source_filename": document.filename if document else None,
                    "page_number": None, "evidence_snippet": None,
                    "verification_status": "not_found",
                }
                provenance[field] = original
            original.update({
                "reviewed_value": checked["raw_value"],
                "reviewed_page_number": checked["page_number"],
                "reviewed_evidence_snippet": checked["evidence_snippet"],
                "reviewed_verification_status": checked["verification_status"],
            })
        validation = SchemaValidator().validate(updated_data, extraction.schema_type)
        validation["quality_issues"] = DataQualityChecker().check(updated_data)

        await self.ext_repo.update_extracted_data(extraction.id, updated_data)
        await self.ext_repo.update_review_status(extraction.id, "edited")
        await self.audit_repo.log_action(
            document_id=document_id,
            action="edited",
            reviewer=reviewer,
            details={"extraction_id": extraction.id,
                     "original": original_data,
                     "raw_data": context.get("raw_extracted_data", original_data),
                     "edits": edits, "provenance": provenance,
                     "validation": validation},
        )
        return {"status": "edited", "document_id": document_id, "updated_fields": list(edits.keys())}

    async def get_audit_trail(self, document_id: str) -> list[dict]:
        """Get the full audit trail for a document."""
        return await self.audit_repo.get_trail(document_id)
