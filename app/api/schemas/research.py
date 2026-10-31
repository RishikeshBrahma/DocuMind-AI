"""Research and RAG request/response schemas."""
from pydantic import BaseModel, Field
from app.config import settings


class Citation(BaseModel):
    """A citation linking an answer to a source."""
    document_id: int
    document_name: str
    page_number: int
    text_snippet: str
    relevance_score: float
    source_id: str | None = None
    source_type: str | None = None
    version_number: int | None = None


class QuestionRequest(BaseModel):
    """Request schema for asking a question."""
    question: str = Field(..., min_length=1, max_length=20000, description="The question to answer")
    document_ids: list[int] | None = Field(default=None, description="Limit to specific documents")
    top_k: int = Field(default=settings.RETRIEVAL_FINAL_CONTEXT_COUNT, ge=1, le=20,
                        description="Number of passages to include in final evidence context")
    conversation_history: list[dict[str, str]] | None = Field(
        default=None, max_length=20,
        description="Prior conversation messages [{'role': 'user'|'assistant', 'content': '...'}]"
    )
    conversation_id: int | None = Field(default=None, description="Persist this turn in an owned conversation")


class IndexResponse(BaseModel):
    document_count: int
    chunk_count: int
    rebuilt: bool


class QuestionResponse(BaseModel):
    """Response schema for a question answer."""
    question: str
    answer: str
    summary: str | None = None
    citations: list[Citation]
    confidence: float
    trace_id: str | None = None
    message_id: int | None = None


class IndexPendingResponse(BaseModel):
    """Explicit continuation token returned while the required corpus indexes."""
    status: str = "indexing"
    job_id: str
    catalog_hash: str
    status_url: str
    message: str


class IndexBuildJobStatus(BaseModel):
    job_id: str
    catalog_hash: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    document_count: int | None = None
    chunk_count: int | None = None
    error: str | None = None


class SingleDocumentSummary(BaseModel):
    document_id: int
    filename: str
    overview: str
    key_findings: list[str] = Field(default_factory=list)
    limitations: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class SummarizeRequest(BaseModel):
    document_ids: list[int] = Field(..., description="Documents to summarize")


class SummarizeResponse(BaseModel):
    document_ids: list[int]
    summaries: dict[int, SingleDocumentSummary]
    cross_document_synthesis: str | None = None
    agreements: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)


class ComparisonRequest(BaseModel):
    """Request schema for paper comparison."""
    document_ids: list[int] = Field(..., description="Documents to compare")
    title: str | None = Field(default=None, max_length=255, description="Optional label for saved history")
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
    comparison_id: int | None = None
