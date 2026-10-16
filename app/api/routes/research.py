"""RAG research endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_db, get_vector_store
from app.api.schemas.research import (
    QuestionRequest,
    QuestionResponse,
    ComparisonRequest,
    ComparisonResponse,
)
from app.rag.qa_chain import QAChain
from app.rag.comparison import PaperComparison
from app.rag.retriever import Retriever

router = APIRouter()


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(
    request: QuestionRequest,
    db: AsyncSession = Depends(get_db),
):
    """Ask a question across the document corpus."""
    vector_store = get_vector_store()
    retriever = Retriever(vector_store)
    qa_chain = QAChain(retriever=retriever)

    answer = await qa_chain.answer(
        question=request.question,
        document_ids=request.document_ids,
        top_k=request.top_k,
    )
    return answer


@router.post("/compare", response_model=ComparisonResponse)
async def compare_papers(
    request: ComparisonRequest,
    db: AsyncSession = Depends(get_db),
):
    """Compare two or more research papers."""
    if len(request.document_ids) < 2:
        raise HTTPException(
            status_code=400, detail="At least 2 documents required for comparison."
        )

    vector_store = get_vector_store()
    comparison = PaperComparison(vector_store=vector_store)
    result = await comparison.compare(
        document_ids=request.document_ids,
        aspects=request.aspects,
    )
    return result
