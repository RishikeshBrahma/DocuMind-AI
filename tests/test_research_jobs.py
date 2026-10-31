"""Persistence, recovery, readiness, and output-scope checks for durable research jobs.

Pure unit tests run everywhere. The DB-backed tests need a migrated Supabase
Postgres (``TEST_DATABASE_URL``, see ``tests/conftest.py``) and skip otherwise.
"""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.database.models import Document, ResearchJob, ResearchJobEvent
from app.rag import research_jobs
from app.rag.indexer import DocumentIndexer
from app.rag.research_jobs import (
    ResearchJobError, ResearchJobManager, ScopeChanged, ready_documents, research_dedupe_key,
)


# ---------------------------------------------------------------------------
# Pure unit tests
# ---------------------------------------------------------------------------


def _doc(doc_id="d1", *, status="completed", is_current=True, errors=None, version=1, content_hash="h"):
    return SimpleNamespace(
        id=doc_id, status=status, is_current=is_current, version_number=version,
        content_hash=content_hash, filename=f"{doc_id}.pdf", logical_document_id=f"logical-{doc_id}",
        doc_metadata={"processing": {"status": status, "errors": errors or []}},
    )


def _dedupe(**overrides):
    values = dict(owner_id="u1", question="q", document_scope=["b", "a"], source_versions=[],
                  conversation_id=None, conversation_history=[], top_k=5, corpus_fingerprint="f")
    values.update(overrides)
    return research_dedupe_key(**values)


def test_dedupe_key_is_order_insensitive_for_scope_but_owner_and_question_sensitive():
    assert _dedupe() == _dedupe(document_scope=["a", "b"])
    assert _dedupe() != _dedupe(owner_id="u2")
    assert _dedupe() != _dedupe(question="other")
    assert _dedupe() != _dedupe(corpus_fingerprint="g")


def test_ready_documents_excludes_failed_superseded_and_unprocessed_versions():
    docs = [_doc("ok"), _doc("old", is_current=False), _doc("queued", status="queued"),
            _doc("err", errors=["boom"])]
    assert [doc.id for doc in ready_documents(docs)] == ["ok"]


def test_corpus_fingerprint_tracks_document_versions():
    first = DocumentIndexer.catalog_hash_for_documents([_doc("a"), _doc("b")])
    assert first == DocumentIndexer.catalog_hash_for_documents([_doc("b"), _doc("a")])
    assert first != DocumentIndexer.catalog_hash_for_documents([_doc("a", version=2), _doc("b")])
    assert first != DocumentIndexer.catalog_hash_for_documents([_doc("a", content_hash="x"), _doc("b")])


def test_safe_error_never_echoes_provider_text():
    category, message = ResearchJobManager._safe_error(RuntimeError("private provider prompt content"))
    assert category == "generation_failed" and "private" not in message
    assert ResearchJobManager._safe_error(ScopeChanged("Access changed."))[0] == "scope_changed"
    assert ResearchJobManager._safe_error(ResearchJobError("gone"))[0] == "job_unavailable"


class _RecordingManager(ResearchJobManager):
    """Capture job updates/events instead of writing them to Postgres."""

    def __init__(self, index_manager=None):
        super().__init__(index_manager)
        self.updates, self.events = [], []

    async def _set_job(self, job_id, **values):
        self.updates.append(values)

    async def _event(self, job_id, event_type, data=None):
        self.events.append(event_type)

    async def _context(self, job_id):
        return None, {}, []


class _CountingStore:
    def __init__(self, counts):
        self.counts = counts

    async def chunk_counts(self, ids):
        return {doc_id: self.counts.get(doc_id, 0) for doc_id in ids}


def test_wait_for_index_is_a_no_op_when_every_document_has_chunks():
    manager = _RecordingManager()
    docs = [_doc("a")]
    job = SimpleNamespace(id="job", corpus_fingerprint=None)
    asyncio.run(manager._wait_for_index(job, docs, _CountingStore({"a": 3})))
    assert manager.events == []
    assert manager.updates == [{"corpus_fingerprint": DocumentIndexer.catalog_hash_for_documents(docs)}]


def test_wait_for_index_embeds_missing_documents_then_reports_ready():
    embedded = []

    class Index:
        async def ensure_indexed(self, documents, _store):
            embedded.extend(doc.id for doc in documents)
            return {"status": "ready"}

    manager = _RecordingManager(Index())
    job = SimpleNamespace(id="job", corpus_fingerprint=None)
    asyncio.run(manager._wait_for_index(job, [_doc("a"), _doc("b")], _CountingStore({"a": 2})))
    assert embedded == ["b"]
    assert manager.events == ["index_waiting", "index_ready"]
    assert {"status": "waiting_for_index"} in manager.updates
    assert manager.updates[-1] == {"status": "running"}


def test_wait_for_index_rejects_a_changed_corpus():
    manager = _RecordingManager()
    job = SimpleNamespace(id="job", corpus_fingerprint="stale")
    with pytest.raises(ScopeChanged):
        asyncio.run(manager._wait_for_index(job, [_doc("a")], _CountingStore({"a": 1})))


# ---------------------------------------------------------------------------
# Postgres-backed tests (skip without TEST_DATABASE_URL)
# ---------------------------------------------------------------------------


class ReadyStore:
    async def chunk_counts(self, ids):
        return {doc_id: 1 for doc_id in ids}


@pytest.fixture
def job_database(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    document_id = str(uuid4())

    async def seed():
        async with session_factory() as session:
            session.add(Document(
                id=document_id, workspace_id=tenant["workspace_id"], owner_id=tenant["user_id"],
                title="source", filename="source.pdf", status="completed", page_count=1,
                logical_document_id=f"logical-{document_id}", version_number=1,
                content_hash="a" * 64, is_current=True,
                doc_metadata={"pages": [{"page_number": 1, "text": "Total workstations: 85"}],
                              "processing": {"status": "completed", "errors": []}},
            ))
            await session.commit()

    asyncio.run(seed())
    monkeypatch.setattr(research_jobs, "async_session_factory", session_factory)
    monkeypatch.setattr(research_jobs, "get_vector_store", lambda: ReadyStore())
    return SimpleNamespace(sessions=session_factory, owner=tenant["user_id"], document_id=document_id)


def _job(env, *, job_id="job-1", status="pending", question="How many workstations?"):
    return ResearchJob(
        id=job_id, dedupe_key=job_id.ljust(64, "d"), owner_user_id=env.owner,
        question=question, document_scope=[env.document_id],
        source_versions=[{"document_id": env.document_id, "version_number": 1, "content_hash": "a" * 64}],
        conversation_id=None, conversation_history=[], top_k=5,
        corpus_fingerprint=None, status=status, trace_id=f"trace-{job_id}",
        created_at=datetime.now(timezone.utc),
    )


def test_research_job_persists_validated_result_and_replayable_answer_events(job_database, monkeypatch):
    env = job_database

    class FakeQA:
        def __init__(self, **_kwargs):
            pass

        async def answer(self, **kwargs):
            assert kwargs["provider_stream"] is True
            return {
                "question": kwargs["question"], "answer": f"85 workstations [Doc {env.document_id}, Page 1]",
                "summary": "85 workstations", "citations": [{
                    "document_id": env.document_id, "document_name": "source.pdf", "page_number": 1,
                    "text_snippet": "Total workstations: 85", "source_id": "chunk-1",
                    "source_type": "text", "version_number": 1,
                }], "confidence": 0.8, "trace_id": "trace-1",
            }

    monkeypatch.setattr(research_jobs, "QAChain", FakeQA)

    async def run():
        async with env.sessions() as session:
            session.add(_job(env))
            await session.commit()
        await ResearchJobManager()._run("job-1")
        async with env.sessions() as session:
            saved = await session.get(ResearchJob, "job-1")
            events = list((await session.scalars(select(ResearchJobEvent).where(
                ResearchJobEvent.job_id == "job-1"
            ).order_by(ResearchJobEvent.id))).all())
            return saved, events

    saved, events = asyncio.run(run())
    assert saved.status == "completed"
    assert saved.source_versions[0]["version_number"] == 1
    assert saved.result_json["citations"][0]["document_id"] == env.document_id
    assert [event.event_type for event in events][-2:] == ["answer_token", "completed"]


def test_startup_recovery_resumes_pre_generation_jobs_but_interrupts_running(job_database, monkeypatch):
    env = job_database

    async def seed():
        async with env.sessions() as session:
            session.add_all([
                _job(env, job_id="job-1", status="pending"),
                _job(env, job_id="job-2", status="waiting_for_index", question="wait"),
                _job(env, job_id="job-3", status="running", question="may have called provider"),
            ])
            await session.commit()

    asyncio.run(seed())
    submitted = []
    monkeypatch.setattr(ResearchJobManager, "submit", lambda self, job_id: submitted.append(job_id))

    async def run():
        await ResearchJobManager().start()
        async with env.sessions() as session:
            return {job.id: job.status for job in (await session.scalars(select(ResearchJob))).all()}

    statuses = asyncio.run(run())
    assert set(submitted) == {"job-1", "job-2"}
    assert statuses == {"job-1": "pending", "job-2": "pending", "job-3": "interrupted"}


def test_generation_failure_is_safe_and_does_not_persist_partial_answer(job_database, monkeypatch):
    env = job_database

    class FailedQA:
        def __init__(self, **_kwargs):
            pass

        async def answer(self, **_kwargs):
            raise RuntimeError("private provider prompt content")

    monkeypatch.setattr(research_jobs, "QAChain", FailedQA)

    async def run():
        async with env.sessions() as session:
            session.add(_job(env))
            await session.commit()
        await ResearchJobManager()._run("job-1")
        async with env.sessions() as session:
            return await session.get(ResearchJob, "job-1")

    saved = asyncio.run(run())
    assert saved.status == "failed"
    assert saved.result_json is None
    assert "private provider" not in saved.safe_error_message


def test_job_fails_closed_when_owner_loses_document_access(job_database, make_tenant, monkeypatch):
    env = job_database
    stranger = asyncio.run(make_tenant())

    class NeverCalledQA:
        def __init__(self, **_kwargs):
            raise AssertionError("generation must not start for an out-of-scope job")

    monkeypatch.setattr(research_jobs, "QAChain", NeverCalledQA)

    async def run():
        async with env.sessions() as session:
            job = _job(env)
            job.owner_user_id = stranger["user_id"]
            session.add(job)
            await session.commit()
        await ResearchJobManager()._run("job-1")
        async with env.sessions() as session:
            return await session.get(ResearchJob, "job-1")

    saved = asyncio.run(run())
    assert saved.status == "failed"
    assert saved.error_category == "scope_changed"
    assert saved.result_json is None
