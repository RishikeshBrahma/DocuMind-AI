"""Page-aware RAG research endpoints.

Every route requires a verified Supabase identity (``CurrentUser``). Document
scope is resolved from Postgres (own documents plus workspace memberships) and
re-checked after generation, so an answer is never returned or persisted after
the caller lost access to any of its sources.
"""
import asyncio
import json
from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from groq import APITimeoutError, APIConnectionError, APIStatusError, RateLimitError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.dependencies import get_db, get_vector_store
from app.core.security import CurrentUser, get_current_user, require_platform_admin
from app.api.access import accessible_document_ids, require_document_scope, resolve_scope
from app.database.repositories import DocumentRepository
from app.database.models import (
    AuditEvent, ComparisonHistory, Conversation, IndexBuildJob, Message, MessageSource,
    ResearchJob, ResearchJobEvent,
)
from app.database.session import async_session_factory
from app.api.schemas.research import (
    QuestionRequest, QuestionResponse,
    IndexBuildJobStatus, ComparisonRequest, ComparisonResponse,
    IndexResponse, SummarizeRequest, SummarizeResponse,
)
from app.observability import get_request_id
from app.rag.qa_chain import QAChain, MissingModelConfiguration
from app.rag.comparison import PaperComparison
from app.rag.summarizer import DocumentSummarizer
from app.rag.indexer import DocumentIndexer
from app.rag.retriever import Retriever
from app.rag.research_jobs import (
    ResearchJobManager, ready_documents, research_dedupe_key, source_versions_for,
)
from app.rag.vector_store import VectorStoreError

router = APIRouter()

_ACTIVE_JOB_STATUSES = ["pending", "waiting_for_index", "running"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _is_uuid(value) -> bool:
    try:
        UUID(str(value))
    except ValueError:
        return False
    return True


def _ready_documents(documents):
    return ready_documents(documents)


def _citation_document_ids(value) -> set[str]:
    """Collect citation provenance recursively from a service result."""
    found: set[str] = set()
    if isinstance(value, dict):
        if "document_id" in value and "page_number" in value:
            found.add(str(value["document_id"]))
        for child in value.values():
            found.update(_citation_document_ids(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_citation_document_ids(child))
    return found


def _enforce_result_scope(result, allowed_ids, operation: str) -> None:
    allowed = {str(item) for item in allowed_ids}
    if not _citation_document_ids(result).issubset(allowed):
        raise HTTPException(status_code=502, detail=f"{operation} returned invalid source provenance.")


async def _require_still_accessible(db: AsyncSession, user: CurrentUser, document_ids) -> None:
    """Fail closed if a grant was revoked while the model was generating."""
    current = set(await accessible_document_ids(db, user))
    if not {str(item) for item in document_ids}.issubset(current):
        raise HTTPException(status_code=404, detail="One or more documents are no longer available.")


async def _scoped_ready_documents(db: AsyncSession, user: CurrentUser, requested_ids, *, action: str):
    """Validate a requested selection and return ``(all_documents_by_id, ready_by_id)``."""
    scope = await resolve_scope(db, user)
    documents = await DocumentRepository(db).list_documents(
        owner_id=scope.owner_id, workspace_ids=scope.workspace_ids
    )
    by_id = {str(doc.id): doc for doc in documents}
    if requested_ids is not None:
        await require_document_scope(db, requested_ids, user, action=action)
    ready_by_id = {str(doc.id): doc for doc in _ready_documents(documents)}
    return scope, by_id, ready_by_id


async def _ensure_indexed(http_request: Request, documents, vector_store) -> None:
    """Embed any selected completed document that has no stored chunks yet."""
    manager = getattr(http_request.app.state, "index_build_manager", None)
    try:
        if manager is not None and callable(getattr(manager, "ensure_indexed", None)):
            await manager.ensure_indexed(documents, vector_store)
        else:
            counts = await vector_store.chunk_counts([str(doc.id) for doc in documents])
            indexer = DocumentIndexer(vector_store)
            for document in documents:
                if counts.get(str(document.id), 0) == 0:
                    await indexer.index_document(document)
    except Exception as exc:
        # Do not leak provider, document content, or local paths in the API response.
        raise HTTPException(status_code=503, detail="The document index could not be prepared.") from exc


# ---------------------------------------------------------------------------
# Durable research jobs + replayable SSE events.
# ---------------------------------------------------------------------------


def _research_job_payload(job: ResearchJob, *, include_result: bool = False) -> dict:
    return {
        "job_id": job.id, "status": job.status,
        "question": job.question,
        "document_scope": [str(item) for item in (job.document_scope or [])],
        "source_versions": list(job.source_versions or []),
        "conversation_id": str(job.conversation_id) if job.conversation_id else None,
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


def _job_links(job: ResearchJob) -> dict:
    return {"status_url": f"/api/research/jobs/{job.id}",
            "events_url": f"/api/research/jobs/{job.id}/stream"}


async def _authorize_research_job(session, job_id: str, user: CurrentUser):
    """Hide jobs unless the caller owns them and still has access to the exact scope."""
    job = await session.get(ResearchJob, job_id)
    if job is None or job.owner_user_id is None or str(job.owner_user_id) != str(user.id):
        return None
    visible = set(await accessible_document_ids(session, user))
    if not {str(item) for item in (job.document_scope or [])}.issubset(visible):
        return None
    return job


def _conversation_history(conversation: Conversation, visible_ids: set[str]) -> list[dict]:
    """The owner's persisted transcript, minus answers whose sources became inaccessible."""
    history = []
    ordered = sorted(conversation.messages, key=lambda item: (item.created_at, str(item.id)))
    for message in ordered[-20:]:
        if message.role not in {"user", "assistant"}:
            continue
        if message.role == "assistant" and any(
            source.document_id is None or str(source.document_id) not in visible_ids
            for source in message.sources
        ):
            continue
        history.append({"role": message.role, "content": message.content[:12000]})
    return history


async def _owned_conversation(db: AsyncSession, conversation_id: str, user: CurrentUser,
                              *, with_messages: bool = False) -> Conversation:
    if not _is_uuid(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    statement = select(Conversation).where(Conversation.id == conversation_id)
    if with_messages:
        statement = statement.options(
            selectinload(Conversation.messages).selectinload(Message.sources)
        )
    conversation = await db.scalar(statement)
    if conversation is None or str(conversation.owner_id) != str(user.id):
        if conversation is not None:
            db.add(AuditEvent(
                user_id=user.id, action="authorization_denied", resource_type="conversation",
                resource_id=str(conversation_id), outcome="denied", request_id=get_request_id(),
                metadata_json={"operation": "continue_conversation"},
            ))
            await db.commit()
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@router.post("/ask/jobs", status_code=202)
async def create_research_job(
    body: QuestionRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Accept a durable question job; equivalent active submissions are coalesced."""
    manager = getattr(http_request.app.state, "research_job_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Research jobs are not available in this application process.")
    if not body.question.strip():
        raise HTTPException(status_code=422, detail="Question must contain non-whitespace text.")
    conversation = None
    if body.conversation_id is not None:
        conversation = await _owned_conversation(db, body.conversation_id, user, with_messages=True)
        if body.document_ids is None:
            body.document_ids = [str(item) for item in (conversation.document_ids or [])]
    if body.document_ids is not None and not body.document_ids:
        raise HTTPException(status_code=400, detail="Select at least one document.")
    _scope, by_id, ready_by_id = await _scoped_ready_documents(
        db, user, body.document_ids, action="create_research_job",
    )
    if body.document_ids is not None:
        scope = sorted({str(item) for item in body.document_ids})
        if not set(scope).issubset(ready_by_id):
            raise HTTPException(status_code=422, detail="One or more selected documents are not successfully processed.")
    else:
        scope = sorted(ready_by_id)
    if not scope:
        raise HTTPException(status_code=400, detail="No successfully processed documents are available.")

    source_versions = source_versions_for(ready_by_id, scope)
    corpus_fingerprint = DocumentIndexer.catalog_hash_for_documents(
        [ready_by_id[doc_id] for doc_id in scope]
    )
    history = list(body.conversation_history or [])
    if conversation is not None:
        # Prefer the owner's persisted transcript. Do not feed an assistant turn
        # whose citation scope has since become inaccessible back into the model.
        history = _conversation_history(conversation, set(by_id))

    conversation_id = str(body.conversation_id) if body.conversation_id else None
    dedupe_key = research_dedupe_key(
        owner_id=str(user.id), question=body.question.strip(), document_scope=scope,
        source_versions=source_versions, conversation_id=conversation_id,
        conversation_history=history, top_k=body.top_k,
        corpus_fingerprint=corpus_fingerprint,
    )
    existing = await db.scalar(select(ResearchJob).where(
        ResearchJob.dedupe_key == dedupe_key,
        ResearchJob.status.in_(_ACTIVE_JOB_STATUSES),
    ))
    if existing is not None:
        return {**_research_job_payload(existing), "coalesced": True, **_job_links(existing)}

    trace_id = get_request_id() or uuid4().hex
    job = ResearchJob(
        id=uuid4().hex, dedupe_key=dedupe_key, owner_user_id=user.id,
        question=body.question.strip(), document_scope=scope,
        source_versions=source_versions, conversation_id=conversation_id,
        conversation_history=history, top_k=body.top_k,
        corpus_fingerprint=corpus_fingerprint, status="pending", trace_id=trace_id,
        created_at=_utcnow(),
    )
    try:
        async with db.begin_nested():
            db.add(job)
            await db.flush()
    except IntegrityError:
        winner = await db.scalar(select(ResearchJob).where(
            ResearchJob.dedupe_key == dedupe_key,
            ResearchJob.status.in_(_ACTIVE_JOB_STATUSES),
        ))
        if winner is None:
            raise
        return {**_research_job_payload(winner), "coalesced": True, **_job_links(winner)}
    if conversation is not None:
        conversation.document_ids = scope
        conversation.updated_at = _utcnow()
        db.add(Message(conversation_id=conversation.id, role="user", content=job.question,
                       trace_id=trace_id))
    db.add(ResearchJobEvent(job_id=job.id, event_type="job_accepted", data_json={
        "status": "pending", "trace_id": trace_id,
    }))
    db.add(AuditEvent(user_id=user.id, action="research_job_accepted", resource_type="research_job",
                      resource_id=job.id, request_id=trace_id,
                      metadata_json={"document_count": len(scope), "conversation_id": conversation_id}))
    await db.commit()
    manager.submit(job.id)
    return {**_research_job_payload(job), "coalesced": False, **_job_links(job)}


@router.get("/jobs")
async def list_research_jobs(
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """List only this identity's recoverable and recent answer jobs."""
    statement = select(ResearchJob).where(ResearchJob.owner_user_id == user.id)
    jobs = list((await db.scalars(statement.order_by(ResearchJob.created_at.desc()).limit(limit))).all())
    visible = set(await accessible_document_ids(db, user))
    return {"jobs": [_research_job_payload(job, include_result=False) for job in jobs
                     if {str(item) for item in (job.document_scope or [])}.issubset(visible)]}


@router.get("/jobs/{job_id}")
async def get_research_job(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    job = await _authorize_research_job(db, job_id, user)
    if job is None:
        raise HTTPException(status_code=404, detail="Research job not found.")
    return _research_job_payload(job, include_result=True)


@router.get("/jobs/{job_id}/events")
async def get_research_job_events(
    job_id: str,
    after_event_id: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    job = await _authorize_research_job(db, job_id, user)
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
async def stream_research_job(
    job_id: str,
    request: Request,
    last_event_id: int | None = Header(default=None, alias="Last-Event-ID"),
    after_event_id: int = Query(0, ge=0),
    user: CurrentUser = Depends(get_current_user),
):
    """Server-sent events for a job; resumable with ``Last-Event-ID``."""
    cursor = max(last_event_id or 0, after_event_id)
    async with async_session_factory() as session:
        job = await _authorize_research_job(session, job_id, user)
        if job is None:
            raise HTTPException(status_code=404, detail="Research job not found.")

    async def stream_events():
        nonlocal cursor
        while True:
            if await request.is_disconnected():
                return
            async with async_session_factory() as session:
                # Re-authorize every poll: revoked access ends the stream.
                job = await _authorize_research_job(session, job_id, user)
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


# ---------------------------------------------------------------------------
# Index maintenance.
# ---------------------------------------------------------------------------


@router.post("/index", response_model=IndexResponse)
async def rebuild_index(
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    admin: CurrentUser = Depends(require_platform_admin),
):
    """Re-embed every completed document. Platform-admin maintenance action."""
    vector_store = get_vector_store()
    manager = getattr(http_request.app.state, "index_build_manager", None)
    try:
        if manager is not None:
            result = await manager.run_rebuild(db, vector_store, admin.id)
        else:
            result = await DocumentIndexer(vector_store).rebuild(db)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="The document index could not be rebuilt.") from exc
    db.add(AuditEvent(
        user_id=admin.id, action="index_rebuilt", resource_type="index",
        resource_id=result.get("job_id") or result.get("catalog_hash"), request_id=get_request_id(),
        metadata_json={"document_count": result.get("document_count"),
                       "chunk_count": result.get("chunk_count")},
    ))
    return {"document_count": result["document_count"],
            "chunk_count": result["chunk_count"], "rebuilt": True}


@router.get("/index-jobs/{job_id}", response_model=IndexBuildJobStatus)
async def index_job_status(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Return durable status for a rebuild to the admin who started it (or any platform admin).

    Job status exposes only counters and hashes (never document content).
    """
    job = await db.get(IndexBuildJob, job_id)
    authorized = job is not None and (
        user.is_platform_admin
        or str(user.id) in {str(item) for item in (job.authorized_user_ids or [])}
        or (job.owner_user_id is not None and str(job.owner_user_id) == str(user.id))
    )
    if not authorized:
        if job is not None:
            db.add(AuditEvent(
                user_id=user.id, action="authorization_denied", resource_type="index_job",
                resource_id=job_id, outcome="denied", request_id=get_request_id(),
                metadata_json={"operation": "read_job_status"},
            ))
            await db.commit()
        raise HTTPException(status_code=404, detail="Index build job was not found.")
    return {
        "job_id": job.id, "catalog_hash": job.catalog_hash,
        "status": job.status, "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "document_count": job.document_count, "chunk_count": job.chunk_count,
        "error": job.error_type,
    }


# ---------------------------------------------------------------------------
# Synchronous question answering.
# ---------------------------------------------------------------------------


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(
    request: QuestionRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Answer only from retrieved evidence in documents the caller can access."""
    conversation = None
    if request.conversation_id is not None:
        conversation = await _owned_conversation(db, request.conversation_id, user)
        if request.document_ids is None:
            request.document_ids = [str(item) for item in (conversation.document_ids or [])]
    if request.document_ids is not None and len(request.document_ids) == 0:
        raise HTTPException(status_code=400, detail="Document selection is empty. Please select at least one document.")
    scope, _by_id, ready_by_id = await _scoped_ready_documents(
        db, user, request.document_ids, action="research",
    )
    if request.document_ids is not None:
        allowed_ids = sorted({str(item) for item in request.document_ids})
        if set(allowed_ids) - set(ready_by_id):
            raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")
    else:
        allowed_ids = sorted(ready_by_id)

    vector_store = get_vector_store()
    await _ensure_indexed(http_request, [ready_by_id[doc_id] for doc_id in allowed_ids], vector_store)

    qa_chain = QAChain(retriever=Retriever(vector_store))
    try:
        answer = await qa_chain.answer(
            question=request.question,
            document_ids=allowed_ids,
            top_k=request.top_k,
            conversation_history=request.conversation_history,
            workspace_ids=scope.workspace_ids,
        )
        _enforce_result_scope(answer, allowed_ids, "Research")
        await _require_still_accessible(db, user, allowed_ids)
        db.add(AuditEvent(
            user_id=user.id, action="research_requested", resource_type="research",
            resource_id=answer.get("trace_id"), request_id=get_request_id(),
            metadata_json={"document_ids": allowed_ids,
                           "outcome": "answered" if answer.get("citations") else "abstained"},
        ))
        if conversation is not None:
            if request.document_ids is not None and set(allowed_ids) != {
                str(item) for item in (conversation.document_ids or [])
            }:
                conversation.document_ids = allowed_ids
            db.add(Message(conversation_id=conversation.id, role="user", content=request.question))
            response_message = Message(
                conversation_id=conversation.id, role="assistant", content=answer["answer"],
                trace_id=answer.get("trace_id"),
            )
            db.add(response_message)
            await db.flush()
            answer["message_id"] = str(response_message.id)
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
            conversation.updated_at = _utcnow()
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


# ---------------------------------------------------------------------------
# Comparison (+ saved, owner-scoped history) and summarization.
# ---------------------------------------------------------------------------


@router.post("/compare", response_model=ComparisonResponse)
async def compare_papers(
    request: ComparisonRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Compare selected completed papers the caller can access, using scoped evidence."""
    requested = [str(item) for item in request.document_ids]
    if len(set(requested)) < 2:
        raise HTTPException(status_code=400, detail="At least 2 distinct documents are required for comparison.")
    _scope, by_id, ready_by_id = await _scoped_ready_documents(db, user, requested, action="compare")
    if set(requested) - set(ready_by_id):
        raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")
    vector_store = get_vector_store()
    await _ensure_indexed(http_request, [ready_by_id[doc_id] for doc_id in set(requested)], vector_store)
    comparison = PaperComparison(vector_store=vector_store)
    try:
        result = await comparison.compare(document_ids=requested, aspects=request.aspects)
        _enforce_result_scope(result, requested, "Comparison")
        await _require_still_accessible(db, user, requested)
        result_payload = (
            result.model_dump(mode="json") if hasattr(result, "model_dump") else dict(result)
        )
        title = (request.title or "").strip()
        if not title:
            title = "Compare: " + ", ".join(by_id[item].filename for item in requested)
        source_versions = source_versions_for(by_id, requested)
        history = ComparisonHistory(
            owner_id=user.id,
            comparison_type="documents",
            title=title[:255],
            source_document_ids=requested,
            source_versions=source_versions,
            result_json=result_payload,
            request_id=get_request_id(),
        )
        db.add(history)
        await db.flush()
        result_payload = {**result_payload, "comparison_id": str(history.id)}
        history.result_json = result_payload
        db.add(AuditEvent(
            user_id=user.id, action="documents_compared", resource_type="document_set",
            resource_id=",".join(sorted(requested))[:128], request_id=get_request_id(),
        ))
        db.add(AuditEvent(
            user_id=user.id, action="comparison_saved", resource_type="comparison",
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


def _history_summary(item: ComparisonHistory) -> dict:
    return {
        "id": str(item.id),
        "title": item.title,
        "comparison_type": item.comparison_type,
        "source_document_ids": [str(value) for value in (item.source_document_ids or [])],
        "source_versions": item.source_versions or [],
        "created_at": item.created_at.isoformat(),
    }


async def _owned_comparison(db: AsyncSession, comparison_id: str, user: CurrentUser,
                            operation: str) -> ComparisonHistory:
    if not _is_uuid(comparison_id):
        raise HTTPException(status_code=404, detail="Comparison not found.")
    item = await db.get(ComparisonHistory, comparison_id)
    if item is None or item.owner_id is None or str(item.owner_id) != str(user.id):
        if item is not None:
            db.add(AuditEvent(
                user_id=user.id, action="authorization_denied", resource_type="comparison",
                resource_id=str(comparison_id), outcome="denied", request_id=get_request_id(),
                metadata_json={"operation": operation},
            ))
            await db.commit()
        raise HTTPException(status_code=404, detail="Comparison not found.")
    await require_document_scope(db, item.source_document_ids or [], user, action=operation)
    return item


@router.get("/comparisons")
async def list_comparison_history(
    limit: int = Query(default=30, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """List a user's saved comparisons only while all source documents remain visible."""
    visible = set(await accessible_document_ids(db, user))
    result = await db.execute(
        select(ComparisonHistory)
        .where(ComparisonHistory.owner_id == user.id)
        .order_by(ComparisonHistory.created_at.desc(), ComparisonHistory.id.desc())
        .limit(limit)
    )
    items = result.scalars().all()
    retained = [
        _history_summary(item)
        for item in items
        if item.source_document_ids
        and {str(value) for value in item.source_document_ids}.issubset(visible)
    ]
    db.add(AuditEvent(
        user_id=user.id, action="comparison_history_listed", resource_type="comparison",
        outcome="success", request_id=get_request_id(), metadata_json={"count": len(retained)},
    ))
    return {"comparisons": retained}


@router.get("/comparisons/{comparison_id}")
async def get_comparison_history(
    comparison_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    item = await _owned_comparison(db, comparison_id, user, "read_comparison_history")
    db.add(AuditEvent(
        user_id=user.id, action="comparison_history_read", resource_type="comparison",
        resource_id=str(item.id), request_id=get_request_id(),
    ))
    return {**_history_summary(item), "result": item.result_json}


@router.delete("/comparisons/{comparison_id}")
async def delete_comparison_history(
    comparison_id: str,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    item = await _owned_comparison(db, comparison_id, user, "delete_comparison_history")
    db.add(AuditEvent(
        user_id=user.id, action="comparison_history_deleted", resource_type="comparison",
        resource_id=str(item.id), request_id=get_request_id(),
    ))
    await db.delete(item)
    return {"deleted": True}


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_documents(
    request: SummarizeRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    """Summarize the caller's accessible completed documents and synthesize findings."""
    if not request.document_ids:
        raise HTTPException(status_code=400, detail="At least one document must be selected.")
    requested = [str(item) for item in request.document_ids]
    _scope, _by_id, ready_by_id = await _scoped_ready_documents(db, user, requested, action="summarize")
    if set(requested) - set(ready_by_id):
        raise HTTPException(status_code=422, detail="Selected documents are not successfully processed.")

    vector_store = get_vector_store()
    await _ensure_indexed(http_request, [ready_by_id[doc_id] for doc_id in set(requested)], vector_store)
    summarizer = DocumentSummarizer(vector_store=vector_store)
    try:
        result = await summarizer.summarize_documents(requested)
        _enforce_result_scope(result, requested, "Summary")
        await _require_still_accessible(db, user, requested)
        db.add(AuditEvent(
            user_id=user.id, action="documents_summarized", resource_type="document_set",
            resource_id=",".join(sorted(requested))[:128], request_id=get_request_id(),
        ))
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
