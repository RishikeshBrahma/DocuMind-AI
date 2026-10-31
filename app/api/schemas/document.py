"""Document request and response schemas."""
from datetime import datetime
from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    """Response schema for a document."""
    id: str
    filename: str
    storage_path: str | None = None
    size_bytes: int = 0
    status: str = "queued"
    progress: float = 0.0
    page_count: int | None = None
    processing_error: str | None = None
    logical_document_id: str | None = None
    version_number: int = 1
    is_current: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None

    class Config:
        from_attributes = True


class DocumentListResponse(BaseModel):
    """Response schema for document list."""
    documents: list[DocumentResponse]
    total: int


class DocumentStatusResponse(BaseModel):
    """Response schema for document status."""
    document_id: str
    status: str
    progress: float
    processing_error: str | None = None


class ValidationIssue(BaseModel):
    """A single validation issue."""
    field: str
    issue_type: str  # missing, invalid, duplicate, conflict
    message: str
    severity: str = "warning"  # info, warning, error


class ValidationIssuesResponse(BaseModel):
    """Response schema for validation issues."""
    document_id: str
    issues: list[ValidationIssue]
