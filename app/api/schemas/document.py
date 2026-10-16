"""Document request and response schemas."""
from datetime import datetime
from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    """Response schema for a document."""
    id: int
    filename: str
    file_path: str
    file_size: int
    status: str = "uploaded"
    progress: float = 0.0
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
    document_id: int
    status: str
    progress: float


class ValidationIssue(BaseModel):
    """A single validation issue."""
    field: str
    issue_type: str  # missing, invalid, duplicate, conflict
    message: str
    severity: str = "warning"  # info, warning, error


class ValidationIssuesResponse(BaseModel):
    """Response schema for validation issues."""
    document_id: int
    issues: list[ValidationIssue]
