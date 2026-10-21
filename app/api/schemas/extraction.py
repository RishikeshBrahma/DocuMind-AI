"""Extraction request and response schemas."""
from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class ExtractionRequest(BaseModel):
    """Request schema for data extraction."""
    schema_type: str = Field(default="default", description="Extraction schema type")
    custom_fields: list[str] | None = Field(default=None, description="Custom fields to extract")


class ExtractionResponse(BaseModel):
    """Response schema for an extraction."""
    id: int
    document_id: int
    schema_type: str
    extracted_data: dict[str, Any]
    raw_extracted_data: dict[str, Any] = Field(default_factory=dict)
    reviewed_data: dict[str, Any] | None = None
    confidence: float | None = None
    status: str = "completed"
    created_at: datetime | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)

    class Config:
        from_attributes = True


class ExtractionResultResponse(BaseModel):
    """Response schema for extraction result details."""
    id: int
    document_id: int
    schema_type: str
    extracted_data: dict[str, Any]
    raw_extracted_data: dict[str, Any] = Field(default_factory=dict)
    reviewed_data: dict[str, Any] | None = None
    confidence: float | None = None
    review_status: str = "pending"  # pending, approved, rejected, edited
    created_at: datetime | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)

    class Config:
        from_attributes = True
