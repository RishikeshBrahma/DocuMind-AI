"""Durable, owner-scoped research jobs with safe recovery and replayable events."""
import asyncio
import hashlib
import json
from datetime import datetime
from uuid import uuid4

from sqlalchemy import select, update

from app.access import accessible_document_ids
from app.config import settings
from app.database.models import (
    AuditEvent, Conversation, Document, Message, MessageSource, ResearchJob,
    ResearchJobEvent, User,
)
from app.database.repositories import DocumentRepository
from app.database.session import async_session_factory
from app.dependencies import get_vector_store
from app.observability import get_request_id, reset_request_id, set_request_id
from app.rag.indexer import DocumentIndexer
from app.rag.qa_chain import QAChain
from app.rag.retriever import Retriever


class ResearchJobError(RuntimeError):
    """A safe, expected failure in a research job lifecycle."""


class ScopeChanged(ResearchJobError):
    pass


def _ready_documents(documents):
    return [doc for doc in documents
            if getattr(doc, "is_current", True)
            and doc.status == "completed"
            and (doc.metadata_json or {}).get("processing", {}).get("status") != "failed"
            and not (doc.metadata_json or {}).get("processing", {}).get("errors")]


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

    def __init__(self, index_manager):
        self.index_manager = index_manager
        self._tasks: dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()
        self._stopping = False

    async def start(self) -> None:
        """Recover jobs while the index manager holds the singleton runtime lease."""
        async with async_session_factory() as session:
            active = list((await session.scalars(select(ResearchJob).where(
                ResearchJob.status.in_(["pending", "waiting_for_index", "running"])
            ))).all())
            resumable = []
            now = datetime.utcnow()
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
                    # Index builds are deterministic and are safe to re-check/requeue.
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
                                         data_json=data or {}, created_at=datetime.utcnow()))
            await session.commit()

    async def _set_job(self, job_id: str, **values) -> None:
        async with async_session_factory() as session:
            await session.execute(update(ResearchJob).where(ResearchJob.id == job_id).values(**values))
            await session.commit()

    async def _context(self, job_id: str):
        """Reload exact source versions and confirm current user access."""
        async with async_session_factory() as session:
            job = await session.get(ResearchJob, job_id)
            if job is None:
                raise ResearchJobError("Research job is unavailable.")
            owner = await session.get(User, job.owner_user_id) if job.owner_user_id is not None else None
            if settings.AUTH_ENABLED and (owner is None or not owner.is_active):
                raise ScopeChanged("The account is no longer available.")
            role = owner.role if owner is not None else None
            visible_ids = set(await accessible_document_ids(session, job.owner_user_id, role))
            scope = list(job.document_scope or [])
            if settings.AUTH_ENABLED and not set(scope).issubset(visible_ids):
                raise ScopeChanged("Document access changed before the answer completed.")
            docs = _ready_documents(await DocumentRepository(session).list_documents(sorted(visible_ids)))
            by_id = {doc.id: doc for doc in docs}
            if not scope or not set(scope).issubset(by_id):
                raise ScopeChanged("The selected document versions are no longer current and ready.")
            snapshots = job.source_versions or []
            for snapshot in snapshots:
                doc = by_id.get(snapshot.get("document_id"))
                if (doc is None or (doc.version_number or 1) != snapshot.get("version_number")
                        or (doc.content_hash or "") != (snapshot.get("content_hash") or "")):
                    raise ScopeChanged("A selected document version changed before processing.")
            if job.conversation_id is not None:
                conversation = await session.get(Conversation, job.conversation_id)
                if conversation is None or conversation.owner_id != job.owner_user_id:
                    raise ScopeChanged("The conversation is no longer available.")
            return job, by_id, docs, role

    async def _wait_for_index(self, job, documents, vector_store) -> None:
        fingerprint = DocumentIndexer.catalog_hash_for_documents(documents)
        if job.corpus_fingerprint and job.corpus_fingerprint != fingerprint:
            raise ScopeChanged("The accessible document corpus changed before processing.")
        await self._set_job(job.id, corpus_fingerprint=fingerprint)
        readiness = await self.index_manager.ready_or_enqueue(documents, vector_store, job.owner_user_id)
        if readiness.get("status") == "ready":
            return
        index_job_id = readiness["job_id"]
        await self._set_job(job.id, status="waiting_for_index", index_job_id=index_job_id)
        await self._event(job.id, "index_waiting", {"index_job_id": index_job_id,
                                                    "corpus_fingerprint": fingerprint})
        while not self._stopping:
            await asyncio.sleep(0.5)
            await self._context(job.id)
            state = await self.index_manager.get_job(index_job_id)
            if state is None:
                raise ResearchJobError("The required index job could not be found.")
            if state.get("status") == "completed":
                if state.get("catalog_hash") != fingerprint:
                    raise ScopeChanged("The index completed for a different corpus version.")
                await self._set_job(job.id, status="running")
                await self._event(job.id, "index_ready", {"index_job_id": index_job_id,
                                                           "corpus_fingerprint": fingerprint})
                return
            if state.get("status") in {"failed", "interrupted"}:
                # Rebuild is idempotent. Requeue only the index, never an answer
                # generation that might already have run.
                next_readiness = await self.index_manager.ready_or_enqueue(documents, vector_store, job.owner_user_id)
                if next_readiness.get("status") == "ready":
                    await self._set_job(job.id, status="running")
                    return
                index_job_id = next_readiness["job_id"]
                await self._set_job(job.id, index_job_id=index_job_id)
                await self._event(job.id, "index_waiting", {"index_job_id": index_job_id,
                                                            "corpus_fingerprint": fingerprint,
                                                            "requeued": True})
        raise asyncio.CancelledError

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
                    job.started_at = datetime.utcnow()
                job.status = "running"
                await session.commit()
            job_request_token = set_request_id(trace_id)
            job, documents_by_id, documents, _role = await self._context(job_id)
            vector_store = get_vector_store()
            await self._wait_for_index(job, documents, vector_store)
            job, _documents_by_id, _docs, _role = await self._context(job_id)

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
            citation_ids = set()
            for citation in result.get("citations", []):
                doc_id, page = citation.get("document_id"), citation.get("page_number")
                if doc_id not in job.document_scope or not isinstance(page, int) or page < 1:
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
                        job.completed_at = datetime.utcnow()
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
                    job.completed_at = datetime.utcnow()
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

    async def _complete(self, job_id: str, result: dict, citation_ids: set[int]) -> None:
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
            owner = await session.get(User, job.owner_user_id) if job.owner_user_id is not None else None
            if settings.AUTH_ENABLED and (owner is None or not owner.is_active):
                raise ScopeChanged("The account is no longer available.")
            visible = set(await accessible_document_ids(
                session, job.owner_user_id, owner.role if owner else None
            ))
            if settings.AUTH_ENABLED and not set(job.document_scope or []).issubset(visible):
                raise ScopeChanged("Document access changed before the answer completed.")
            conversation = await session.get(Conversation, job.conversation_id) if job.conversation_id else None
            if job.conversation_id and (conversation is None or conversation.owner_id != job.owner_user_id):
                raise ScopeChanged("The conversation is no longer available.")
            result_json = dict(result)
            result_json["job_id"] = job.id
            job.result_json = result_json
            job.citation_references = citations
            job.status = "completed"
            job.completed_at = datetime.utcnow()
            if conversation is not None:
                response_message = Message(conversation_id=conversation.id, role="assistant",
                                           content=answer, trace_id=job.trace_id)
                session.add(response_message)
                await session.flush()
                result_json["message_id"] = response_message.id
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
                conversation.updated_at = datetime.utcnow()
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
