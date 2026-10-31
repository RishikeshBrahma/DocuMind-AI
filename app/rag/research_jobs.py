"""Durable, owner-scoped research jobs with safe recovery and replayable events.

Identity is the Supabase user id stored on the job (``owner_user_id``). Every
stage re-resolves the owner's accessible documents from Postgres, so a revoked
workspace membership or a deleted/replaced document version fails the job closed
instead of persisting or delivering an answer built from now-private text.

With pgvector, documents are embedded when they are processed. "Waiting for the
index" therefore only means: every selected, completed document has stored
chunks; any that do not are embedded on demand (idempotently) before answering.
"""
import asyncio
import hashlib
import json
from datetime import datetime, timezone

from sqlalchemy import select, update

from app.api.access import accessible_document_ids
from app.database.models import (
    AuditEvent, Conversation, Message, MessageSource, ResearchJob, ResearchJobEvent,
)
from app.database.repositories import DocumentRepository
from app.database.session import async_session_factory
from app.dependencies import get_vector_store
from app.observability import reset_request_id, set_request_id
from app.rag.indexer import DocumentIndexer
from app.rag.qa_chain import QAChain
from app.rag.retriever import Retriever


class ResearchJobError(RuntimeError):
    """A safe, expected failure in a research job lifecycle."""


class ScopeChanged(ResearchJobError):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ready_documents(documents):
    """Current, successfully processed documents that may be used as evidence."""
    return [doc for doc in documents
            if getattr(doc, "is_current", True)
            and doc.status == "completed"
            and (doc.doc_metadata or {}).get("processing", {}).get("status") != "failed"
            and not (doc.doc_metadata or {}).get("processing", {}).get("errors")]


def source_versions_for(documents_by_id: dict, scope) -> list[dict]:
    """Snapshot the exact document versions a job or comparison was built from."""
    return [{
        "document_id": str(doc_id),
        "logical_document_id": documents_by_id[doc_id].logical_document_id,
        "version_number": documents_by_id[doc_id].version_number or 1,
        "content_hash": documents_by_id[doc_id].content_hash,
        "filename": documents_by_id[doc_id].filename,
    } for doc_id in scope]


def research_dedupe_key(*, owner_id, question, document_scope, source_versions,
                        conversation_id, conversation_history, top_k, corpus_fingerprint) -> str:
    """Fingerprint every input that changes execution or result ownership."""
    payload = {
        "owner_id": owner_id, "question": question,
        "document_scope": sorted(document_scope), "source_versions": source_versions,
        "conversation_id": conversation_id, "conversation_history": conversation_history,
        "top_k": top_k, "corpus_fingerprint": corpus_fingerprint,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


class ResearchJobManager:
    """Runs accepted answer jobs once and resumes only work safe before generation."""

    TERMINAL = {"completed", "failed", "interrupted"}

    def __init__(self, index_manager=None):
        self.index_manager = index_manager
        self._tasks: dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()
        self._stopping = False

    async def start(self) -> None:
        """Fail possibly-generated jobs closed and resume work that is safe to repeat."""
        async with async_session_factory() as session:
            active = list((await session.scalars(select(ResearchJob).where(
                ResearchJob.status.in_(["pending", "waiting_for_index", "running"])
            ))).all())
            resumable = []
            now = _utcnow()
            for job in active:
                if job.status == "running":
                    # Provider invocation may have happened. Never replay a possibly
                    # billable/non-idempotent generation request after restart.
                    job.status = "interrupted"
                    job.completed_at = now
                    job.error_category = "process_interrupted"
                    job.safe_error_message = "The answer job stopped before it could be safely completed. Submit a new question to retry."
                    session.add(ResearchJobEvent(job_id=job.id, event_type="failure", data_json={
                        "category": job.error_category, "message": job.safe_error_message,
                    }))
                else:
                    # Pending work and index waits have not entered model generation.
                    # Embedding is deterministic and safe to re-check/repeat.
                    job.status = "pending"
                    resumable.append(job.id)
                    session.add(ResearchJobEvent(job_id=job.id, event_type="recovery_resumed", data_json={
                        "status": "pending", "safe_to_resume": True,
                    }))
            await session.commit()
        for job_id in resumable:
            self.submit(job_id)

    def submit(self, job_id: str) -> None:
        if self._stopping:
            raise RuntimeError("Research job manager is shutting down.")
        current = self._tasks.get(job_id)
        if current and not current.done():
            return
        task = asyncio.create_task(self._run(job_id), name=f"research-{job_id}")
        self._tasks[job_id] = task
        task.add_done_callback(lambda _task, key=job_id: self._tasks.pop(key, None))

    async def _event(self, job_id: str, event_type: str, data: dict | None = None) -> None:
        async with async_session_factory() as session:
            session.add(ResearchJobEvent(job_id=job_id, event_type=event_type,
                                         data_json=data or {}, created_at=_utcnow()))
            await session.commit()

    async def _set_job(self, job_id: str, **values) -> None:
        async with async_session_factory() as session:
            await session.execute(update(ResearchJob).where(ResearchJob.id == job_id).values(**values))
            await session.commit()

    async def _context(self, job_id: str):
        """Reload exact source versions and confirm the owner's current access."""
        async with async_session_factory() as session:
            job = await session.get(ResearchJob, job_id)
            if job is None:
                raise ResearchJobError("Research job is unavailable.")
            if job.owner_user_id is None:
                raise ScopeChanged("The account is no longer available.")
            owner_id = str(job.owner_user_id)
            visible_ids = set(await accessible_document_ids(session, owner_id))
            scope = [str(item) for item in (job.document_scope or [])]
            if not scope or not set(scope).issubset(visible_ids):
                raise ScopeChanged("Document access changed before the answer completed.")
            docs = ready_documents(await DocumentRepository(session).list_documents(document_ids=scope))
            by_id = {str(doc.id): doc for doc in docs}
            if not set(scope).issubset(by_id):
                raise ScopeChanged("The selected document versions are no longer current and ready.")
            for snapshot in job.source_versions or []:
                doc = by_id.get(str(snapshot.get("document_id")))
                if (doc is None or (doc.version_number or 1) != snapshot.get("version_number")
                        or (doc.content_hash or "") != (snapshot.get("content_hash") or "")):
                    raise ScopeChanged("A selected document version changed before processing.")
            if job.conversation_id is not None:
                conversation = await session.get(Conversation, job.conversation_id)
                if conversation is None or str(conversation.owner_id) != owner_id:
                    raise ScopeChanged("The conversation is no longer available.")
            return job, by_id, docs

    async def _wait_for_index(self, job, documents, vector_store) -> None:
        """Ensure every scoped document has stored pgvector chunks before answering."""
        fingerprint = DocumentIndexer.catalog_hash_for_documents(documents)
        if job.corpus_fingerprint and job.corpus_fingerprint != fingerprint:
            raise ScopeChanged("The selected document corpus changed before processing.")
        await self._set_job(job.id, corpus_fingerprint=fingerprint)
        counts = await vector_store.chunk_counts([str(doc.id) for doc in documents])
        missing = [doc for doc in documents if counts.get(str(doc.id), 0) == 0]
        if not missing:
            return
        await self._set_job(job.id, status="waiting_for_index")
        await self._event(job.id, "index_waiting", {
            "corpus_fingerprint": fingerprint, "pending_document_count": len(missing),
        })
        ensure = getattr(self.index_manager, "ensure_indexed", None)
        if callable(ensure):
            await ensure(missing, vector_store)
        else:
            indexer = DocumentIndexer(vector_store)
            for document in missing:
                await indexer.index_document(document)
        if self._stopping:
            raise asyncio.CancelledError
        # Access may have changed while embedding; re-check before continuing.
        await self._context(job.id)
        await self._set_job(job.id, status="running")
        await self._event(job.id, "index_ready", {"corpus_fingerprint": fingerprint})

    @staticmethod
    def _safe_error(exc: Exception) -> tuple[str, str]:
        name = type(exc).__name__
        if "Timeout" in name:
            return "provider_timeout", "The answer provider timed out. Submit a new question to retry."
        if "RateLimit" in name:
            return "provider_rate_limited", "The answer provider is rate limited. Submit a new question later."
        if isinstance(exc, ScopeChanged):
            return "scope_changed", str(exc)
        if isinstance(exc, ResearchJobError):
            return "job_unavailable", str(exc)
        return "generation_failed", "The answer could not be generated. Submit a new question to retry."

    async def _run(self, job_id: str) -> None:
        job_request_token = None
        try:
            async with async_session_factory() as session:
                job = await session.get(ResearchJob, job_id)
                if job is None or job.status in self.TERMINAL:
                    return
                trace_id = job.trace_id
                if job.started_at is None:
                    job.started_at = _utcnow()
                job.status = "running"
                await session.commit()
            job_request_token = set_request_id(trace_id)
            job, _documents_by_id, documents = await self._context(job_id)
            vector_store = get_vector_store()
            await self._wait_for_index(job, documents, vector_store)
            job, _documents_by_id, _docs = await self._context(job_id)

            async def stage(name: str) -> None:
                await self._event(job_id, name, {"trace_id": job.trace_id})

            result = await QAChain(retriever=Retriever(vector_store)).answer(
                question=job.question,
                document_ids=list(job.document_scope or []),
                top_k=job.top_k,
                conversation_history=job.conversation_history or None,
                on_stage=stage,
                provider_stream=True,
            )
            scope = {str(item) for item in (job.document_scope or [])}
            citation_ids = set()
            for citation in result.get("citations", []):
                doc_id, page = str(citation.get("document_id")), citation.get("page_number")
                if doc_id not in scope or not isinstance(page, int) or page < 1:
                    raise ResearchJobError("Citation validation failed.")
                citation_ids.add(doc_id)
            await self._context(job_id)  # re-check access immediately before persistence/delivery
            await self._complete(job_id, result, citation_ids)
        except asyncio.CancelledError:
            async with async_session_factory() as session:
                job = await session.get(ResearchJob, job_id)
                if job and job.status not in self.TERMINAL:
                    if job.status == "waiting_for_index":
                        # Safe startup recovery will re-check/requeue the idempotent build.
                        pass
                    else:
                        job.status = "interrupted"
                        job.completed_at = _utcnow()
                        job.error_category = "process_interrupted"
                        job.safe_error_message = "The answer job stopped before it could be safely completed. Submit a new question to retry."
                        session.add(ResearchJobEvent(job_id=job.id, event_type="failure", data_json={
                            "category": job.error_category, "message": job.safe_error_message,
                        }))
                    await session.commit()
            raise
        except Exception as exc:
            category, message = self._safe_error(exc)
            async with async_session_factory() as session:
                job = await session.get(ResearchJob, job_id)
                if job and job.status not in self.TERMINAL:
                    job.status = "failed"
                    job.completed_at = _utcnow()
                    job.error_category = category
                    job.safe_error_message = message
                    if category == "scope_changed":
                        session.add(AuditEvent(user_id=job.owner_user_id, action="research_job_scope_revoked",
                                               resource_type="research_job", resource_id=job.id,
                                               outcome="denied", request_id=job.trace_id))
                    session.add(ResearchJobEvent(job_id=job.id, event_type="failure", data_json={
                        "category": category, "message": message,
                    }))
                    await session.commit()
        finally:
            if job_request_token is not None:
                reset_request_id(job_request_token)

    async def _complete(self, job_id: str, result: dict, citation_ids: set[str]) -> None:
        """Persist answer, transcript, citations, and replayable output atomically."""
        answer = result.get("answer", "")
        citations = result.get("citations", [])
        chunks = [answer[index:index + 48] for index in range(0, len(answer), 48)]
        async with async_session_factory() as session:
            job = await session.get(ResearchJob, job_id)
            if job is None or job.status in self.TERMINAL:
                return
            # Access may have been revoked after generation. Do not persist a
            # result that any subsequent status/event read could expose.
            if job.owner_user_id is None:
                raise ScopeChanged("The account is no longer available.")
            owner_id = str(job.owner_user_id)
            visible = set(await accessible_document_ids(session, owner_id))
            if not {str(item) for item in (job.document_scope or [])}.issubset(visible):
                raise ScopeChanged("Document access changed before the answer completed.")
            conversation = await session.get(Conversation, job.conversation_id) if job.conversation_id else None
            if job.conversation_id and (conversation is None or str(conversation.owner_id) != owner_id):
                raise ScopeChanged("The conversation is no longer available.")
            result_json = dict(result)
            result_json["job_id"] = job.id
            job.result_json = result_json
            job.citation_references = citations
            job.status = "completed"
            job.completed_at = _utcnow()
            if conversation is not None:
                response_message = Message(conversation_id=conversation.id, role="assistant",
                                           content=answer, trace_id=job.trace_id)
                session.add(response_message)
                await session.flush()
                result_json["message_id"] = str(response_message.id)
                job.result_json = result_json
                for citation in citations:
                    session.add(MessageSource(
                        message_id=response_message.id, document_id=citation.get("document_id"),
                        document_name=citation.get("document_name"), page_number=citation.get("page_number"),
                        chunk_id=citation.get("source_id"), source_type=citation.get("source_type"),
                        text_snippet=citation.get("text_snippet"),
                        metadata_json={"version_number": citation.get("version_number")},
                    ))
                if conversation.title == "New conversation":
                    conversation.title = job.question[:200]
                conversation.document_ids = list(job.document_scope or [])
                conversation.updated_at = _utcnow()
            session.add(AuditEvent(user_id=job.owner_user_id, action="research_job_completed",
                                   resource_type="research_job", resource_id=job.id,
                                   request_id=job.trace_id, metadata_json={
                                       "citation_count": len(citations), "document_count": len(job.document_scope or []),
                                   }))
            for fragment in chunks:
                session.add(ResearchJobEvent(job_id=job.id, event_type="answer_token",
                                             data_json={"text": fragment}))
            session.add(ResearchJobEvent(job_id=job.id, event_type="completed", data_json={
                "status": "completed", "citation_count": len(citations),
                "citation_references": citations, "trace_id": job.trace_id,
            }))
            await session.commit()

    async def shutdown(self) -> None:
        """Stop local tasks; interrupted generations are never retried automatically."""
        self._stopping = True
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
