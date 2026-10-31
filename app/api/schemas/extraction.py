"""Extraction request and response schemas."""
from datetime import datetime
from typing import Any
from typing import Literal
import re
from pydantic import BaseModel, Field, field_validator


class ExtractionFieldSpec(BaseModel):
    """User-configurable field contract for a structured extraction."""
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=500)
    data_type: Literal["text", "string", "integer", "number", "decimal", "boolean", "date", "currency", "percentage", "list", "object"] = "text"
    unit: str | None = Field(default=None, max_length=40)
    required: bool = False
    aliases: list[str] = Field(default_factory=list, max_length=20)
    instructions: str = Field(default="", max_length=1000)
    validation_rules: dict[str, Any] = Field(default_factory=dict)
    output_format: str = Field(default="native", max_length=40)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
            raise ValueError("Field names must start with a letter and contain only letters, numbers, or underscores.")
        return value


class ExtractionRequest(BaseModel):
    """Request schema for data extraction."""
    schema_type: str = Field(default="default", description="Extraction schema type")
    custom_fields: list[str] | None = Field(default=None, description="Custom fields to extract")
    field_specs: list[ExtractionFieldSpec] | None = Field(default=None, max_length=50)
    template_id: str | None = None


class ExtractionTemplateCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    fields: list[ExtractionFieldSpec] = Field(min_length=1, max_length=50)

    @field_validator("fields")
    @classmethod
    def unique_field_names(cls, fields):
        names = [field.name.casefold() for field in fields]
        if len(names) != len(set(names)):
            raise ValueError("Template field names must be unique.")
        return fields


class ExtractionTemplateUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    fields: list[ExtractionFieldSpec] | None = Field(default=None, min_length=1, max_length=50)

    @field_validator("fields")
    @classmethod
    def unique_field_names(cls, fields):
        if fields is not None:
            names = [field.name.casefold() for field in fields]
            if len(names) != len(set(names)):
                raise ValueError("Template field names must be unique.")
        return fields


class ExtractionResponse(BaseModel):
    """Response schema for an extraction."""
    id: str
    document_id: str
    schema_type: str
    extracted_data: dict[str, Any]
    raw_extracted_data: dict[str, Any] = Field(default_factory=dict)
    reviewed_data: dict[str, Any] | None = None
    confidence: float | None = None
    status: str = "completed"
    created_at: datetime | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)
    template_id: str | None = None
    template_version: int | None = None
    template_snapshot: dict[str, Any] | None = None
    reviewer: str | None = None
    reviewed_at: datetime | None = None

    class Config:
        from_attributes = True


class ExtractionResultResponse(BaseModel):
    """Response schema for extraction result details."""
    id: str
    document_id: str
    schema_type: str
    extracted_data: dict[str, Any]
    raw_extracted_data: dict[str, Any] = Field(default_factory=dict)
    reviewed_data: dict[str, Any] | None = None
    confidence: float | None = None
    review_status: str = "pending"  # pending, approved, rejected, edited
    created_at: datetime | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)
    template_id: str | None = None
    template_version: int | None = None
    template_snapshot: dict[str, Any] | None = None
    reviewer: str | None = None
    reviewed_at: datetime | None = None

    class Config:
        from_attributes = True
