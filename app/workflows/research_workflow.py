"""LangGraph RAG research workflow."""
from typing import TypedDict
from langgraph.graph import StateGraph, END
from loguru import logger


class ResearchState(TypedDict):
    """State for the research workflow."""
    question: str
    document_ids: list[int] | None
    retrieved_passages: list[dict] | None
    context: str | None
    answer: str | None
    citations: list[dict] | None
    needs_more_context: bool
    iteration: int


def retrieve_passages(state: ResearchState) -> ResearchState:
    """Retrieve relevant passages from vector store."""
    from app.rag.retriever import Retriever
    from app.rag.vector_store import VectorStore
    from app.config import settings

    vector_store = VectorStore(index_dir=str(settings.VECTOR_INDEX_DIR))
    retriever = Retriever(vector_store)

    passages = retriever.retrieve(
        query=state["question"],
        document_ids=state.get("document_ids"),
        top_k=5,
    )
    state["retrieved_passages"] = passages
    state["context"] = retriever.format_context(passages)
    logger.info(f"Retrieved {len(passages)} passages")
    return state


def generate_answer(state: ResearchState) -> ResearchState:
    """Generate an answer using the LLM."""
    state["answer"] = ""  # Placeholder - actual LLM call in async context
    state["status"] = "answered"
    return state


def extract_citations(state: ResearchState) -> ResearchState:
    """Extract citations from the answer."""
    from app.rag.citations import CitationExtractor
    extractor = CitationExtractor()
    state["citations"] = extractor.extract_citations(
        answer=state.get("answer", ""),
        passages=state.get("retrieved_passages", []),
    )
    return state


def check_sufficiency(state: ResearchState) -> str:
    """Check if the answer is sufficient."""
    if state.get("needs_more_context") and state.get("iteration", 0) < 3:
        return "retrieve_more"
    return "done"


def build_research_workflow() -> StateGraph:
    """Build the research RAG workflow graph."""
    workflow = StateGraph(ResearchState)

    workflow.add_node("retrieve", retrieve_passages)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("cite", extract_citations)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "cite")
    workflow.add_conditional_edges(
        "cite",
        check_sufficiency,
        {"retrieve_more": "retrieve", "done": END},
    )

    return workflow.compile()
