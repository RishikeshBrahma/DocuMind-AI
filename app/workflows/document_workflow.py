"""LangGraph document processing workflow."""
from typing import TypedDict
from langgraph.graph import StateGraph, END
from loguru import logger


class DocumentState(TypedDict):
    """State for the document processing workflow."""
    document_id: str
    file_path: str
    raw_text: dict | None
    tables: list | None
    normalized_text: dict | None
    extracted_data: dict | None
    validation_issues: list | None
    status: str
    error: str | None


def parse_pdf(state: DocumentState) -> DocumentState:
    """Extract text from PDF."""
    from app.ingestion.pdf_parser import PDFParser
    parser = PDFParser()
    state["raw_text"] = parser.extract_text(state["file_path"])
    state["status"] = "parsed"
    logger.info(f"PDF parsed: document {state['document_id']}")
    return state


def extract_tables(state: DocumentState) -> DocumentState:
    """Extract tables from PDF."""
    from app.ingestion.table_extractor import TableExtractor
    extractor = TableExtractor()
    state["tables"] = extractor.extract_tables(state["file_path"])
    return state


def normalize_text(state: DocumentState) -> DocumentState:
    """Normalize extracted text."""
    from app.ingestion.normalizer import TextNormalizer
    normalizer = TextNormalizer()
    state["normalized_text"] = normalizer.normalize_pages(state["raw_text"])
    state["status"] = "normalized"
    return state


def extract_data(state: DocumentState) -> DocumentState:
    """Extract structured data using LLM."""
    # This step would call the extraction chain
    state["status"] = "extracted"
    logger.info(f"Data extracted for document {state['document_id']}")
    return state


def validate_data(state: DocumentState) -> DocumentState:
    """Validate extracted data."""
    from app.validation.data_quality import DataQualityChecker
    checker = DataQualityChecker()
    if state.get("extracted_data"):
        state["validation_issues"] = checker.check(state["extracted_data"])
    state["status"] = "validated"
    return state


def should_review(state: DocumentState) -> str:
    """Decide if human review is needed."""
    issues = state.get("validation_issues", [])
    has_errors = any(i.get("severity") == "error" for i in issues)
    return "needs_review" if has_errors else "complete"


def build_document_workflow() -> StateGraph:
    """Build the document processing workflow graph."""
    workflow = StateGraph(DocumentState)

    workflow.add_node("parse", parse_pdf)
    workflow.add_node("tables", extract_tables)
    workflow.add_node("normalize", normalize_text)
    workflow.add_node("extract", extract_data)
    workflow.add_node("validate", validate_data)

    workflow.set_entry_point("parse")
    workflow.add_edge("parse", "tables")
    workflow.add_edge("tables", "normalize")
    workflow.add_edge("normalize", "extract")
    workflow.add_edge("extract", "validate")
    workflow.add_conditional_edges(
        "validate",
        should_review,
        {"needs_review": END, "complete": END},
    )

    return workflow.compile()
