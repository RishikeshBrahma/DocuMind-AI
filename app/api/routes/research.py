"""Page-aware RAG research endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from groq import APITimeoutError, APIConnectionError, APIStatusError, RateLimitError
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_db, get_vector_store
from app.database.repositories import DocumentRepository
from app.api.schemas.research import (
    QuestionRequest, QuestionResponse, ComparisonRequest, ComparisonResponse,
    IndexResponse,
)
from app.rag.qa_chain import QAChain, MissingModelConfiguration
from app.rag.comparison import PaperComparison
from app.rag.indexer import DocumentIndexer
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStoreError

router = APIRouter()


def _ready_documents(documents):
    return [doc for doc in documents
            if doc.status == "completed"
            and (doc.metadata_json or {}).get("processing", {}).get("status") != "failed"
            and not (doc.metadata_json or {}).get("processing", {}).get("errors")]


async def _ensure_index(db, vector_store):
    try:
        return await DocumentIndexer(vector_store).ensure_current(db)
    except Exception as exc:
        # Do not leak provider, document content, or local paths in the API response.
        raise HTTPException(status_code=503, detail="The document index could not be loaded or rebuilt.") from exc


@router.post("/index", response_model=IndexResponse)
async def rebuild_index(db: AsyncSession = Depends(get_db)):
    """Rebuild the persisted index from successfully processed documents."""
    vector_store = get_vector_store()
    try:
        result = await DocumentIndexer(vector_store).rebuild(db)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="The document index could not be rebuilt.") from exc
    return {**result, "rebuilt": True}


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest, db: AsyncSession = Depends(get_db)):
    """Answer from retrieved evidence belonging to completed documents only."""
    vector_store = get_vector_store()
    await _ensure_index(db, vector_store)
    documents = await DocumentRepository(db).list_documents()
    ready = _ready_documents(documents)
    ready_ids = {doc.id for doc in ready}
    if request.document_ids is not None:
        missing = set(request.document_ids) - {doc.id for doc in documents}
        if missing:
            raise HTTPException(status_code=404, detail="One or more selected documents were not found.")
        unprocessed = set(request.document_ids) - ready_ids
        if unprocessed:
            raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")
        allowed_ids = request.document_ids
    else:
        allowed_ids = sorted(ready_ids)

    qa_chain = QAChain(retriever=Retriever(vector_store))
    try:
        return await qa_chain.answer(
            question=request.question, document_ids=allowed_ids, top_k=request.top_k,
        )
    except MissingModelConfiguration as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except APITimeoutError as exc:
        raise HTTPException(status_code=504, detail="Research answer generation timed out.") from exc
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Research answer provider is rate limited.") from exc
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail="Research answer provider returned an error.") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="Research answer provider is unavailable.") from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail="The document index could not complete retrieval.") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Research answer generation failed.") from exc


@router.post("/compare", response_model=ComparisonResponse)
async def compare_papers(request: ComparisonRequest, db: AsyncSession = Depends(get_db)):
    """Compare selected completed papers using evidence retrieved per document."""
    if len(set(request.document_ids)) < 2:
        raise HTTPException(status_code=400, detail="At least 2 distinct documents are required for comparison.")
    vector_store = get_vector_store()
    await _ensure_index(db, vector_store)
    documents = await DocumentRepository(db).list_documents()
    by_id = {doc.id: doc for doc in documents}
    missing = set(request.document_ids) - by_id.keys()
    if missing:
        raise HTTPException(status_code=404, detail="One or more selected documents were not found.")
    if set(request.document_ids) - {doc.id for doc in _ready_documents(documents)}:
        raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")
    comparison = PaperComparison(vector_store=vector_store)
    try:
        return await comparison.compare(document_ids=request.document_ids, aspects=request.aspects)
    except MissingModelConfiguration as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except APITimeoutError as exc:
        raise HTTPException(status_code=504, detail="Paper comparison timed out.") from exc
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Paper comparison provider is rate limited.") from exc
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail="Paper comparison provider returned an error.") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="Paper comparison provider is unavailable.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Paper comparison returned malformed structured output.") from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail="The document index could not complete retrieval.") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Paper comparison generation failed.") from exc
