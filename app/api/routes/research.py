"""Page-aware RAG research endpoints."""
import asyncio
import inspect
import json
from datetime import datetime
from uuid import uuid4
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from groq import APITimeoutError, APIConnectionError, APIStatusError, RateLimitError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from app.dependencies import get_db, get_vector_store
from app.database.repositories import DocumentRepository
from app.api.schemas.research import (
    QuestionRequest, QuestionResponse, IndexPendingResponse, IndexBuildJobStatus,
    ComparisonRequest, ComparisonResponse,
    IndexResponse, SummarizeRequest, SummarizeResponse,
)
from app.rag.qa_chain import QAChain, MissingModelConfiguration
from app.rag.comparison import PaperComparison
from app.rag.summarizer import DocumentSummarizer
from app.rag.indexer import DocumentIndexer
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStoreError
from app.database.models import (
    Conversation, Message, MessageSource, DocumentPermission, AuditEvent,
    ComparisonHistory, ResearchJob, ResearchJobEvent,
)
from app.access import accessible_document_ids, require_document_scope, require_role
from app.config import settings
from sqlalchemy import select
from app.observability import get_request_id
from app.database.session import async_session_factory
from app.rag.indexer import DocumentIndexer
from app.rag.research_jobs import research_dedupe_key
from app.rag.research_jobs import ResearchJobManager

router = APIRouter()


def _research_job_payload(job: ResearchJob, *, include_result: bool = False) -> dict:
    return {
        "job_id": job.id, "status": job.status,
        "question": job.question,
        "document_scope": list(job.document_scope or []),
        "source_versions": list(job.source_versions or []),
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "corpus_fingerprint": job.corpus_fingerprint,
        "index_job_id": job.index_job_id,
        "error_category": job.error_category,
        "error": job.safe_error_message,
        "trace_id": job.trace_id,
        "result": job.result_json if include_result and job.status == "completed" else None,
    }


async def _authorize_research_job(session, job_id: str, user_id: int | None, role: str | None):
    """Hide jobs unless the caller owns them and still has access to the exact scope."""
    job = await session.get(ResearchJob, job_id)
    if job is None or (settings.AUTH_ENABLED and user_id != job.owner_user_id):
        return None
    visible = set(await accessible_document_ids(session, user_id, role))
    if settings.AUTH_ENABLED and not set(job.document_scope or []).issubset(visible):
        return None
    return job


@router.post("/ask/jobs", status_code=202)
async def create_research_job(body: QuestionRequest, http_request: Request,
                              db: AsyncSession = Depends(get_db)):
    """Accept a durable question job; equivalent active submissions are coalesced."""
    user_id = getattr(http_request.state, "user_id", None)
    role = getattr(http_request.state, "user_role", None)
    manager = getattr(http_request.app.state, "research_job_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Research jobs are not available in this application process.")
    if not body.question.strip():
        raise HTTPException(status_code=422, detail="Question must contain non-whitespace text.")
    conversation = None
    if body.conversation_id is not None:
        if user_id is None:
            raise HTTPException(status_code=401, detail="Sign in to continue this conversation.")
        conversation = await db.scalar(select(Conversation).options(
            selectinload(Conversation.messages).selectinload(Message.sources)
        ).where(Conversation.id == body.conversation_id))
        if conversation is None or conversation.owner_id != user_id:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        if body.document_ids is None:
            body.document_ids = list(conversation.document_ids or [])
    visible_ids = set(await accessible_document_ids(db, user_id, role))
    all_ready = _ready_documents(await DocumentRepository(db).list_documents(sorted(visible_ids)))
    ready_by_id = {doc.id: doc for doc in all_ready}
    if body.document_ids is not None:
        if not body.document_ids:
            raise HTTPException(status_code=400, detail="Select at least one document.")
        await require_document_scope(db, body.document_ids, visible_ids, http_request, action="create_research_job")
        scope = sorted(set(body.document_ids))
        if not set(scope).issubset(ready_by_id):
            raise HTTPException(status_code=422, detail="One or more selected documents are not successfully processed.")
    else:
        scope = sorted(ready_by_id)
    if not scope:
        raise HTTPException(status_code=400, detail="No successfully processed documents are available.")

    source_versions = [{
        "document_id": doc_id,
        "logical_document_id": ready_by_id[doc_id].logical_document_id,
        "version_number": ready_by_id[doc_id].version_number or 1,
        "content_hash": ready_by_id[doc_id].content_hash,
        "filename": ready_by_id[doc_id].filename,
    } for doc_id in scope]
    corpus_fingerprint = DocumentIndexer.catalog_hash_for_documents(all_ready)
    history = list(body.conversation_history or [])
    if conversation is not None:
        # Prefer the owner's persisted transcript. Do not feed an assistant turn
        # whose citation scope has since become inaccessible back into the model.
        history = []
        for message in sorted(conversation.messages, key=lambda item: item.id)[-20:]:
            if message.role not in {"user", "assistant"}:
                continue
            if message.role == "assistant" and any(
                source.document_id is None or source.document_id not in visible_ids
                for source in message.sources
            ):
                continue
            history.append({"role": message.role, "content": message.content[:12000]})

    dedupe_key = research_dedupe_key(
        owner_id=user_id, question=body.question.strip(), document_scope=scope,
        source_versions=source_versions, conversation_id=body.conversation_id,
        conversation_history=history, top_k=body.top_k,
        corpus_fingerprint=corpus_fingerprint,
    )
    existing = await db.scalar(select(ResearchJob).where(
        ResearchJob.dedupe_key == dedupe_key,
        ResearchJob.status.in_(["pending", "waiting_for_index", "running"]),
    ))
    if existing is not None:
        return {**_research_job_payload(existing), "coalesced": True,
                "status_url": f"/api/research/jobs/{existing.id}",
                "events_url": f"/api/research/jobs/{existing.id}/stream"}

    trace_id = get_request_id() or uuid4().hex
    job = ResearchJob(
        id=uuid4().hex, dedupe_key=dedupe_key, owner_user_id=user_id,
        question=body.question.strip(), document_scope=scope,
        source_versions=source_versions, conversation_id=body.conversation_id,
        conversation_history=history, top_k=body.top_k,
        corpus_fingerprint=corpus_fingerprint, status="pending", trace_id=trace_id,
        created_at=datetime.utcnow(),
    )
    try:
        async with db.begin_nested():
            db.add(job)
            await db.flush()
    except IntegrityError:
        winner = await db.scalar(select(ResearchJob).where(
            ResearchJob.dedupe_key == dedupe_key,
            ResearchJob.status.in_(["pending", "waiting_for_index", "running"]),
        ))
        if winner is None:
            raise
        return {**_research_job_payload(winner), "coalesced": True,
                "status_url": f"/api/research/jobs/{winner.id}",
                "events_url": f"/api/research/jobs/{winner.id}/stream"}
    if conversation is not None:
        conversation.document_ids = scope
        conversation.updated_at = datetime.utcnow()
        db.add(Message(conversation_id=conversation.id, role="user", content=job.question,
                       trace_id=trace_id))
    db.add(ResearchJobEvent(job_id=job.id, event_type="job_accepted", data_json={
        "status": "pending", "trace_id": trace_id,
    }))
    db.add(AuditEvent(user_id=user_id, action="research_job_accepted", resource_type="research_job",
                      resource_id=job.id, request_id=trace_id,
                      metadata_json={"document_count": len(scope), "conversation_id": body.conversation_id}))
    await db.commit()
    manager.submit(job.id)
    return {**_research_job_payload(job), "coalesced": False,
            "status_url": f"/api/research/jobs/{job.id}",
            "events_url": f"/api/research/jobs/{job.id}/stream"}


@router.get("/jobs")
async def list_research_jobs(request: Request, limit: int = Query(20, ge=1, le=100),
                             db: AsyncSession = Depends(get_db)):
    """List only this identity's recoverable and recent answer jobs."""
    user_id = getattr(request.state, "user_id", None)
    statement = select(ResearchJob).where(ResearchJob.owner_user_id == user_id)
    jobs = list((await db.scalars(statement.order_by(ResearchJob.created_at.desc()).limit(limit))).all())
    visible = set(await accessible_document_ids(db, user_id, getattr(request.state, "user_role", None)))
    return {"jobs": [_research_job_payload(job, include_result=False) for job in jobs
                     if set(job.document_scope or []).issubset(visible)]}


@router.get("/jobs/{job_id}")
async def get_research_job(job_id: str, request: Request, db: AsyncSession = Depends(get_db)):
    job = await _authorize_research_job(db, job_id, getattr(request.state, "user_id", None),
                                        getattr(request.state, "user_role", None))
    if job is None:
        raise HTTPException(status_code=404, detail="Research job not found.")
    return _research_job_payload(job, include_result=True)


@router.get("/jobs/{job_id}/events")
async def get_research_job_events(job_id: str, request: Request, after_event_id: int = Query(0, ge=0),
                                 db: AsyncSession = Depends(get_db)):
    job = await _authorize_research_job(db, job_id, getattr(request.state, "user_id", None),
                                        getattr(request.state, "user_role", None))
    if job is None:
        raise HTTPException(status_code=404, detail="Research job not found.")
    rows = (await db.scalars(select(ResearchJobEvent).where(
        ResearchJobEvent.job_id == job_id, ResearchJobEvent.id > after_event_id,
    ).order_by(ResearchJobEvent.id).limit(200))).all()
    return {"events": [{"id": row.id, "event": row.event_type, "data": row.data_json}
                       for row in rows],
            "last_event_id": rows[-1].id if rows else after_event_id,
            "status": job.status}


@router.get("/jobs/{job_id}/stream")
async def stream_research_job(job_id: str, request: Request,
                              last_event_id: int | None = Header(default=None, alias="Last-Event-ID"),
                              after_event_id: int = Query(0, ge=0)):
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    cursor = max(last_event_id or 0, after_event_id)
    async with async_session_factory() as session:
        job = await _authorize_research_job(session, job_id, user_id, role)
        if job is None:
            raise HTTPException(status_code=404, detail="Research job not found.")

    async def stream_events():
        nonlocal cursor
        while True:
            if await request.is_disconnected():
                return
            async with async_session_factory() as session:
                job = await _authorize_research_job(session, job_id, user_id, role)
                if job is None:
                    return
                rows = list((await session.scalars(select(ResearchJobEvent).where(
                    ResearchJobEvent.job_id == job_id, ResearchJobEvent.id > cursor,
                ).order_by(ResearchJobEvent.id).limit(100))).all())
                status = job.status
            for item in rows:
                cursor = item.id
                data = json.dumps(item.data_json or {}, ensure_ascii=False, separators=(",", ":"))
                yield f"id: {item.id}\nevent: {item.event_type}\ndata: {data}\n\n"
            if status in ResearchJobManager.TERMINAL and not rows:
                return
            if not rows:
                yield ": keep-alive\n\n"
                await asyncio.sleep(1)

    return StreamingResponse(stream_events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _ready_documents(documents):
    return [doc for doc in documents
            if getattr(doc, "is_current", True)
            if doc.status == "completed"
            and (doc.metadata_json or {}).get("processing", {}).get("status") != "failed"
            and not (doc.metadata_json or {}).get("processing", {}).get("errors")]


def _citation_document_ids(value) -> set[int]:
    """Collect citation provenance recursively from a service result."""
    found: set[int] = set()
    if isinstance(value, dict):
        if "document_id" in value and "page_number" in value:
            try:
                found.add(int(value["document_id"]))
            except (TypeError, ValueError):
                found.add(-1)
        for child in value.values():
            found.update(_citation_document_ids(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_citation_document_ids(child))
    return found


def _enforce_result_scope(result, allowed_ids: set[int], operation: str) -> None:
    if not _citation_document_ids(result).issubset(allowed_ids):
        raise HTTPException(status_code=502, detail=f"{operation} returned invalid source provenance.")


async def _ensure_index(db, vector_store):
    try:
        return await DocumentIndexer(vector_store).ensure_current_async(db)
    except Exception as exc:
        # Do not leak provider, document content, or local paths in the API response.
        raise HTTPException(status_code=503, detail="The document index could not be loaded or rebuilt.") from exc


@router.post("/index", response_model=IndexResponse)
async def rebuild_index(request: Request, db: AsyncSession = Depends(get_db)):
    """Rebuild the persisted index from successfully processed documents."""
    await require_role(db, request, "admin", action="rebuild_index")
    vector_store = get_vector_store()
    try:
        result = await DocumentIndexer(vector_store).rebuild(db)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="The document index could not be rebuilt.") from exc
    db.add(AuditEvent(user_id=getattr(request.state, "user_id", None), action="index_rebuilt", resource_type="index", resource_id=result.get("catalog_hash"), request_id=get_request_id(), metadata_json={"document_count": result.get("document_count"), "chunk_count": result.get("chunk_count")}))
    return {**result, "rebuilt": True}


@router.post("/ask", response_model=QuestionResponse | IndexPendingResponse)
async def ask_question(request: QuestionRequest, http_request: Request, db: AsyncSession = Depends(get_db)):
    """Answer from retrieved evidence belonging to completed documents only."""
    user_id = getattr(http_request.state, "user_id", None)
    role = getattr(http_request.state, "user_role", None)
    conversation = None
    if request.conversation_id is not None:
        if user_id is None:
            raise HTTPException(status_code=401, detail="Sign in to continue this conversation.")
        conversation = await db.scalar(select(Conversation).where(Conversation.id == request.conversation_id))
        if conversation is None or conversation.owner_id != user_id:
            if conversation is not None:
                db.add(AuditEvent(user_id=user_id, action="authorization_denied", resource_type="conversation", resource_id=str(request.conversation_id), outcome="denied", request_id=get_request_id(), metadata_json={"operation": "continue_conversation"}))
                await db.commit()
            raise HTTPException(status_code=404, detail="Conversation not found.")
        if request.document_ids is None:
            request.document_ids = list(conversation.document_ids or [])
    authorized_ids = await accessible_document_ids(db, user_id, role)
    documents = await DocumentRepository(db).list_documents(authorized_ids)
    ready = _ready_documents(documents)
    ready_ids = {doc.id for doc in ready}
    if request.document_ids is not None:
        if len(request.document_ids) == 0:
            raise HTTPException(status_code=400, detail="Document selection is empty. Please select at least one document.")
        await require_document_scope(db, request.document_ids, authorized_ids, http_request, action="research")
        unprocessed = set(request.document_ids) - ready_ids
        if unprocessed:
            raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")
        allowed_ids = request.document_ids
    else:
        allowed_ids = sorted(ready_ids)

    vector_store = get_vector_store()

    manager = getattr(http_request.app.state, "index_build_manager", None)
    if manager is None:
        # Test/embedder ASGI apps without the project lifespan retain a safe
        # synchronous contract, with index work still offloaded from the loop.
        await _ensure_index(db, vector_store)
    else:
        try:
            enqueue = manager.ready_or_enqueue
            parameters = inspect.signature(enqueue).parameters
            if "user_id" in parameters or len(parameters) >= 3:
                readiness = await enqueue(ready, vector_store, user_id)
            else:
                # Keep small embedders/test managers compatible in the
                # unauthenticated development contract.
                readiness = await enqueue(ready, vector_store)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="The document index could not be prepared.") from exc
        if readiness["status"] == "pending":
            job_id = readiness["job_id"]
            db.add(AuditEvent(
                user_id=user_id, action="research_index_job_queued",
                resource_type="index_job", resource_id=job_id,
                request_id=get_request_id(),
                metadata_json={"document_ids": sorted(allowed_ids), "catalog_hash": readiness["catalog_hash"]},
            ))
            return JSONResponse(status_code=202, content={
                "status": "indexing", "job_id": job_id,
                "catalog_hash": readiness["catalog_hash"],
                "status_url": f"/api/research/index-jobs/{job_id}",
                "message": "The current document corpus is indexing. Continue this question when the job is complete.",
            })

    qa_chain = QAChain(retriever=Retriever(vector_store))
    try:
        answer = await qa_chain.answer(
            question=request.question,
            document_ids=allowed_ids,
            top_k=request.top_k,
            conversation_history=request.conversation_history,
        )
        _enforce_result_scope(answer, set(allowed_ids), "Research")
        # A grant may have been revoked while the model was generating. Fail
        # closed rather than returning an answer composed from now-private text.
        current_ids = set(await accessible_document_ids(db, user_id, role))
        if not set(allowed_ids).issubset(current_ids):
            raise HTTPException(status_code=404, detail="One or more documents are no longer available.")
        db.add(AuditEvent(user_id=user_id, action="research_requested", resource_type="research", resource_id=answer.get("trace_id"), request_id=get_request_id(), metadata_json={"document_ids": sorted(allowed_ids), "outcome": "answered" if answer.get("citations") else "abstained"}))
        if request.conversation_id is not None:
            if request.document_ids is not None and set(request.document_ids) != set(conversation.document_ids or []):
                conversation.document_ids = request.document_ids
            question_message = Message(conversation_id=conversation.id, role="user", content=request.question)
            db.add(question_message)
            response_message = Message(
                conversation_id=conversation.id, role="assistant", content=answer["answer"],
                trace_id=answer.get("trace_id"),
            )
            db.add(response_message)
            await db.flush()
            answer["message_id"] = response_message.id
            for citation in answer.get("citations", []):
                db.add(MessageSource(
                    message_id=response_message.id, document_id=citation.get("document_id"),
                    document_name=citation.get("document_name"), page_number=citation.get("page_number"),
                    chunk_id=citation.get("source_id"), source_type=citation.get("source_type"),
                    text_snippet=citation.get("text_snippet"),
                    metadata_json={"version_number": citation.get("version_number")},
                ))
            if conversation.title == "New conversation":
                conversation.title = request.question[:200]
        return answer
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
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Research answer generation failed.") from exc


@router.get("/index-jobs/{job_id}", response_model=IndexBuildJobStatus)
async def index_job_status(job_id: str, request: Request, db: AsyncSession = Depends(get_db)):
    """Return durable readiness/error details for an indexing continuation."""
    from app.database.models import IndexBuildJob
    job = await db.get(IndexBuildJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Index build job was not found.")
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    if settings.AUTH_ENABLED and role != "admin" and user_id not in (job.authorized_user_ids or []):
        db.add(AuditEvent(user_id=user_id, action="authorization_denied", resource_type="index_job", resource_id=job_id, outcome="denied", request_id=get_request_id(), metadata_json={"operation": "read_job_status"}))
        await db.commit()
        raise HTTPException(status_code=404, detail="Index build job was not found.")
    current_ids = set(await accessible_document_ids(db, user_id, role))
    if settings.AUTH_ENABLED and role != "admin" and not set(job.document_scope or []).issubset(current_ids):
        db.add(AuditEvent(user_id=user_id, action="authorization_denied", resource_type="index_job", resource_id=job_id, outcome="denied", request_id=get_request_id(), metadata_json={"operation": "job_scope_revoked"}))
        await db.commit()
        raise HTTPException(status_code=404, detail="Index build job was not found.")
    if settings.AUTH_ENABLED:
        db.add(AuditEvent(user_id=user_id, action="index_job_status_viewed", resource_type="index_job", resource_id=job_id, request_id=get_request_id(), metadata_json={"admin_access": role == "admin"}))
    return {
        "job_id": job.id, "catalog_hash": job.catalog_hash,
        "status": job.status, "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "document_count": job.document_count, "chunk_count": job.chunk_count,
        "error": job.error_type,
    }


@router.post("/compare", response_model=ComparisonResponse)
async def compare_papers(request: ComparisonRequest, http_request: Request, db: AsyncSession = Depends(get_db)):
    """Compare selected completed papers using evidence retrieved per document."""
    if len(set(request.document_ids)) < 2:
        raise HTTPException(status_code=400, detail="At least 2 distinct documents are required for comparison.")
    user_id = getattr(http_request.state, "user_id", None)
    role = getattr(http_request.state, "user_role", None)
    allowed_ids = set(await accessible_document_ids(db, user_id, role))
    await require_document_scope(db, request.document_ids, allowed_ids, http_request, action="compare")
    documents = await DocumentRepository(db).list_documents(sorted(allowed_ids))
    by_id = {doc.id: doc for doc in documents}
    missing = set(request.document_ids) - by_id.keys()
    if missing:
        raise HTTPException(status_code=404, detail="One or more selected documents were not found.")
    if set(request.document_ids) - {doc.id for doc in _ready_documents(documents)}:
        raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")
    vector_store = get_vector_store()
    await _ensure_index(db, vector_store)
    comparison = PaperComparison(vector_store=vector_store)
    try:
        result = await comparison.compare(document_ids=request.document_ids, aspects=request.aspects)
        _enforce_result_scope(result, set(request.document_ids), "Comparison")
        if not set(request.document_ids).issubset(set(await accessible_document_ids(db, user_id, role))):
            raise HTTPException(status_code=404, detail="One or more documents are no longer available.")
        result_payload = (
            result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        )
        title = (request.title or "").strip()
        if not title:
            title = "Compare: " + ", ".join(by_id[item].filename for item in request.document_ids)
        source_versions = [
            {
                "document_id": by_id[item].id,
                "logical_document_id": by_id[item].logical_document_id,
                "version_number": by_id[item].version_number,
                "content_hash": by_id[item].content_hash,
                "filename": by_id[item].filename,
            }
            for item in request.document_ids
        ]
        history = ComparisonHistory(
            owner_id=user_id,
            comparison_type="documents",
            title=title[:255],
            source_document_ids=list(request.document_ids),
            source_versions=source_versions,
            result_json=result_payload,
            request_id=get_request_id(),
        )
        db.add(history)
        await db.flush()
        result_payload = {**result_payload, "comparison_id": history.id}
        history.result_json = result_payload
        db.add(AuditEvent(user_id=user_id, action="documents_compared", resource_type="document_set", resource_id=",".join(map(str, sorted(request.document_ids))), request_id=get_request_id()))
        db.add(AuditEvent(
            user_id=user_id, action="comparison_saved", resource_type="comparison",
            resource_id=str(history.id), request_id=get_request_id(),
            metadata_json={"comparison_type": "documents", "source_count": len(source_versions)},
        ))
        return ComparisonResponse.model_validate(result_payload)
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
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Paper comparison generation failed.") from exc


def _history_owner_clause(user_id: int | None):
    return ComparisonHistory.owner_id.is_(None) if user_id is None else ComparisonHistory.owner_id == user_id


def _history_summary(item: ComparisonHistory) -> dict:
    return {
        "id": item.id,
        "title": item.title,
        "comparison_type": item.comparison_type,
        "source_document_ids": item.source_document_ids or [],
        "source_versions": item.source_versions or [],
        "created_at": item.created_at.isoformat(),
    }


@router.get("/comparisons")
async def list_comparison_history(
    request: Request,
    limit: int = Query(default=30, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """List a user's saved comparisons only while all source documents remain visible."""
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    visible = set(await accessible_document_ids(db, user_id, role))
    result = await db.execute(
        select(ComparisonHistory)
        .where(_history_owner_clause(user_id))
        .order_by(ComparisonHistory.created_at.desc(), ComparisonHistory.id.desc())
        .limit(limit)
    )
    items = result.scalars().all()
    retained = [
        _history_summary(item)
        for item in items
        if item.source_document_ids
        and set(item.source_document_ids).issubset(visible)
    ]
    db.add(AuditEvent(
        user_id=user_id, action="comparison_history_listed", resource_type="comparison",
        outcome="success", request_id=get_request_id(), metadata_json={"count": len(retained)},
    ))
    return {"comparisons": retained}


@router.get("/comparisons/{comparison_id}")
async def get_comparison_history(
    comparison_id: int,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    item = await db.get(ComparisonHistory, comparison_id)
    if item is None or item.owner_id != user_id:
        if item is not None:
            db.add(AuditEvent(
                user_id=user_id, action="authorization_denied", resource_type="comparison",
                resource_id=str(comparison_id), outcome="denied", request_id=get_request_id(),
                metadata_json={"operation": "read_comparison_history"},
            ))
            await db.commit()
        raise HTTPException(status_code=404, detail="Comparison not found.")
    visible = set(await accessible_document_ids(db, user_id, role))
    await require_document_scope(
        db, item.source_document_ids or [], visible, request, action="read_comparison_history"
    )
    db.add(AuditEvent(
        user_id=user_id, action="comparison_history_read", resource_type="comparison",
        resource_id=str(item.id), request_id=get_request_id(),
    ))
    return {**_history_summary(item), "result": item.result_json}


@router.delete("/comparisons/{comparison_id}")
async def delete_comparison_history(
    comparison_id: int,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    user_id = getattr(request.state, "user_id", None)
    role = getattr(request.state, "user_role", None)
    item = await db.get(ComparisonHistory, comparison_id)
    if item is None or item.owner_id != user_id:
        if item is not None:
            db.add(AuditEvent(
                user_id=user_id, action="authorization_denied", resource_type="comparison",
                resource_id=str(comparison_id), outcome="denied", request_id=get_request_id(),
                metadata_json={"operation": "delete_comparison_history"},
            ))
            await db.commit()
        raise HTTPException(status_code=404, detail="Comparison not found.")
    visible = set(await accessible_document_ids(db, user_id, role))
    await require_document_scope(
        db, item.source_document_ids or [], visible, request, action="delete_comparison_history"
    )
    db.add(AuditEvent(
        user_id=user_id, action="comparison_history_deleted", resource_type="comparison",
        resource_id=str(item.id), request_id=get_request_id(),
    ))
    await db.delete(item)
    return {"deleted": True}


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_documents(request: SummarizeRequest, http_request: Request, db: AsyncSession = Depends(get_db)):
    """Summarize one or more completed documents independently and synthesize findings."""
    if not request.document_ids:
        raise HTTPException(status_code=400, detail="At least one document must be selected.")
    user_id = getattr(http_request.state, "user_id", None)
    role = getattr(http_request.state, "user_role", None)
    allowed_ids = set(await accessible_document_ids(db, user_id, role))
    await require_document_scope(db, request.document_ids, allowed_ids, http_request, action="summarize")
    documents = await DocumentRepository(db).list_documents(sorted(allowed_ids))
    by_id = {doc.id: doc for doc in documents}
    missing = set(request.document_ids) - by_id.keys()
    if missing:
        raise HTTPException(status_code=404, detail="One or more selected documents were not found.")
    ready = {doc.id for doc in _ready_documents(documents)}
    if set(request.document_ids) - ready:
        raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")

    vector_store = get_vector_store()
    await _ensure_index(db, vector_store)
    summarizer = DocumentSummarizer(vector_store=vector_store)
    try:
        result = await summarizer.summarize_documents(request.document_ids)
        _enforce_result_scope(result, set(request.document_ids), "Summary")
        if not set(request.document_ids).issubset(set(await accessible_document_ids(db, user_id, role))):
            raise HTTPException(status_code=404, detail="One or more documents are no longer available.")
        db.add(AuditEvent(user_id=user_id, action="documents_summarized", resource_type="document_set", resource_id=",".join(map(str, sorted(request.document_ids))), request_id=get_request_id()))
        return result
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
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Document summarization failed.") from exc
