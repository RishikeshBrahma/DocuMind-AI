"""Page-aware RAG research endpoints."""
from fastapi import APIRouter, Depends, HTTPException, Request
from groq import APITimeoutError, APIConnectionError, APIStatusError, RateLimitError
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_db, get_vector_store
from app.core.security import CurrentUser, get_current_user, require_platform_admin
from app.api.access import resolve_scope
from app.database.repositories import DocumentRepository
from app.api.schemas.research import (
    QuestionRequest, QuestionResponse,
    IndexBuildJobStatus, ComparisonRequest, ComparisonResponse,
    IndexResponse, SummarizeRequest, SummarizeResponse,
)
from app.rag.qa_chain import QAChain, MissingModelConfiguration
from app.rag.comparison import PaperComparison
from app.rag.summarizer import DocumentSummarizer
from app.rag.indexer import DocumentIndexer
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStoreError

router = APIRouter()


def _ready_documents(documents):
    return [doc for doc in documents
            if doc.status == "completed"
            and not (doc.doc_metadata or {}).get("processing", {}).get("errors")]


@router.post("/index", response_model=IndexResponse)
async def rebuild_index(
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    _admin: CurrentUser = Depends(require_platform_admin),
):
    """Re-embed every completed document. Platform-admin maintenance action."""
    vector_store = get_vector_store()
    manager = getattr(http_request.app.state, "index_build_manager", None)
    try:
        if manager is not None:
            result = await manager.run_rebuild(db, vector_store)
        else:
            result = await DocumentIndexer(vector_store).rebuild(db)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="The document index could not be rebuilt.") from exc
    return {"document_count": result["document_count"],
            "chunk_count": result["chunk_count"], "rebuilt": True}


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(
    request: QuestionRequest,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Answer only from retrieved evidence in documents the caller can access."""
    vector_store = get_vector_store()
    scope = await resolve_scope(db, user)
    documents = await DocumentRepository(db).list_documents(
        owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
    ready = _ready_documents(documents)
    ready_ids = {doc.id for doc in ready}

    if request.document_ids is not None:
        if len(request.document_ids) == 0:
            raise HTTPException(status_code=400, detail="Document selection is empty. Please select at least one document.")
        accessible_ids = {doc.id for doc in documents}
        missing = set(request.document_ids) - accessible_ids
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
            question=request.question,
            document_ids=allowed_ids,
            top_k=request.top_k,
            conversation_history=request.conversation_history,
            workspace_ids=scope.workspace_ids,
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


@router.get("/index-jobs/{job_id}", response_model=IndexBuildJobStatus)
async def index_job_status(job_id: str, user: CurrentUser = Depends(get_current_user)):
    """Return durable readiness/error details for a rebuild.

    Job status exposes only counters and hashes (never document content), but is
    still gated behind authentication so it is not an anonymous oracle.
    """
    from app.database.session import async_session_factory
    from app.database.models import IndexBuildJob

    async with async_session_factory() as session:
        job = await session.get(IndexBuildJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Index build job was not found.")
        return {
            "job_id": job.id, "catalog_hash": job.catalog_hash,
            "status": job.status, "created_at": job.created_at.isoformat(),
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "finished_at": job.finished_at.isoformat() if job.finished_at else None,
            "document_count": job.document_count, "chunk_count": job.chunk_count,
            "error": job.error_type,
        }


@router.post("/compare", response_model=ComparisonResponse)
async def compare_papers(
    request: ComparisonRequest,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Compare selected completed papers the caller can access, using scoped evidence."""
    if len(set(request.document_ids)) < 2:
        raise HTTPException(status_code=400, detail="At least 2 distinct documents are required for comparison.")
    vector_store = get_vector_store()
    scope = await resolve_scope(db, user)
    documents = await DocumentRepository(db).list_documents(
        owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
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


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_documents(
    request: SummarizeRequest,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Summarize the caller's accessible completed documents and synthesize findings."""
    if not request.document_ids:
        raise HTTPException(status_code=400, detail="At least one document must be selected.")
    vector_store = get_vector_store()
    scope = await resolve_scope(db, user)
    documents = await DocumentRepository(db).list_documents(
        owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
    by_id = {doc.id: doc for doc in documents}
    missing = set(request.document_ids) - by_id.keys()
    if missing:
        raise HTTPException(status_code=404, detail="One or more selected documents were not found.")
    ready = {doc.id for doc in _ready_documents(documents)}
    if set(request.document_ids) - ready:
        raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")

    summarizer = DocumentSummarizer(vector_store=vector_store)
    try:
        return await summarizer.summarize_documents(request.document_ids)
    except MissingModelConfiguration as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except APITimeoutError as exc:
        raise HTTPException(status_code=504, detail="Document summarization timed out.") from exc
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Document summarization provider is rate limited.") from exc
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail="Document summarization provider returned an error.") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="Document summarization provider is unavailable.") from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail="The document index could not complete retrieval.") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Document summarization failed.") from exc
