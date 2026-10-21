"""Pydantic schema validation for extracted data."""
from typing import Any
from pydantic import BaseModel, Field, ValidationError
from loguru import logger


class ResearchPaperSchema(BaseModel):
    """Validation schema for research paper extractions."""
    title: str = Field(..., min_length=1)
    authors: list[str] | None = None
    abstract: str | None = None
    publication_date: str | None = None
    journal: str | None = None
    doi: str | None = None
    keywords: list[str] | None = None
    methodology: str | None = None
    key_findings: list[str] | None = None
    conclusions: str | None = None


class ClinicalTrialSchema(BaseModel):
    """Validation schema for clinical trial extractions."""
    title: str = Field(..., min_length=1)
    entity: str | None = None
    trial_id: str | None = None
    phase: str | None = None
    sponsor: str | None = None
    condition: str | None = None
    intervention: str | None = None
    primary_outcome: str | None = None
    enrollment: int | None = None


class PatentSchema(BaseModel):
    """Validation schema for patent extractions."""
    title: str = Field(..., min_length=1)
    patent_number: str | None = None
    inventors: list[str] | None = None
    assignee: str | None = None
    filing_date: str | None = None
    grant_date: str | None = None
    abstract: str | None = None
    claims: list[str] | None = None


SCHEMA_MAP = {
    "default": ResearchPaperSchema,
    "research_paper": ResearchPaperSchema,
    "clinical_trial": ClinicalTrialSchema,
    "patent": PatentSchema,
}


class SchemaValidator:
    """Validate extracted data against Pydantic schemas."""

    def validate(self, data: dict[str, Any], schema_type: str = "default") -> dict:
        """Validate data against a schema.

        Returns:
            Dict with 'valid' boolean and 'errors' list.
        """
        schema_class = SCHEMA_MAP.get(schema_type)
        if not schema_class:
            return {"valid": True, "errors": [], "warning": f"No schema for type: {schema_type}"}

        try:
            schema_class(**data)
            return {"valid": True, "errors": []}
        except ValidationError as e:
            errors = [
                {"field": ".".join(str(loc) for loc in err["loc"]), "message": err["msg"]}
                for err in e.errors()
            ]
            logger.warning(f"Validation failed: {len(errors)} errors")
            return {"valid": False, "errors": errors}
