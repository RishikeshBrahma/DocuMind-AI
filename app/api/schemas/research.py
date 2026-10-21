"""Research and RAG request/response schemas."""
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A citation linking an answer to a source."""
    document_id: int
    document_name: str
    page_number: int
    text_snippet: str
    relevance_score: float
    source_id: str | None = None


class QuestionRequest(BaseModel):
    """Request schema for asking a question."""
    question: str = Field(..., description="The question to answer")
    document_ids: list[int] | None = Field(default=None, description="Limit to specific documents")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of passages to retrieve")


class IndexResponse(BaseModel):
    document_count: int
    chunk_count: int
    rebuilt: bool


class QuestionResponse(BaseModel):
    """Response schema for a question answer."""
    question: str
    answer: str
    citations: list[Citation]
    confidence: float


class ComparisonRequest(BaseModel):
    """Request schema for paper comparison."""
    document_ids: list[int] = Field(..., description="Documents to compare")
    aspects: list[str] | None = Field(
        default=None,
        description="Aspects to compare (e.g., methodology, results, conclusions)",
    )


class ComparisonAspect(BaseModel):
    """Comparison result for a single aspect."""
    aspect: str
    summaries: dict[int, str]  # document_id -> summary
    similarities: list[str]
    differences: list[str]
    claim_citations: dict[str, list[Citation]] = Field(default_factory=dict)


class ComparisonResponse(BaseModel):
    """Response schema for paper comparison."""
    document_ids: list[int]
    aspects: list[ComparisonAspect]
    overall_summary: str
