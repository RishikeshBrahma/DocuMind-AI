"""Persistence, recovery, and output-scope checks for durable research jobs."""
import asyncio
from datetime import datetime

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.database.models import Base, Document, ResearchJob, ResearchJobEvent, User
from app.rag import research_jobs
from app.rag.research_jobs import ResearchJobManager


class ReadyIndex:
    async def ready_or_enqueue(self, _docs, _store, _owner):
        return {"status": "ready"}


class WaitingIndex:
    def __init__(self):
        self.states = 0

    async def ready_or_enqueue(self, _docs, _store, _owner):
        return {"status": "pending", "job_id": "index-1"}

    async def get_job(self, _job_id):
        self.states += 1
        return {"status": "completed", "catalog_hash": self.expected_hash}


@pytest.fixture
def job_database(tmp_path, monkeypatch):
    async def make():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'jobs.db'}")
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as session:
            session.add(User(id=1, email="job-owner@example.test", password_hash="x", role="editor"))
            session.add(Document(
                id=100, filename="source.pdf", file_path=str(tmp_path / "source.pdf"),
                status="completed", processed_text="Total workstations: 85",
                page_count=1, owner_id=1, logical_document_id="logical-100",
                version_number=1, content_hash="a" * 64, is_current=True,
                metadata_json={"pages": [{"page_number": 1, "text": "Total workstations: 85"}],
                               "processing": {"status": "completed", "errors": []}},
            ))
            await session.commit()
        monkeypatch.setattr(research_jobs, "async_session_factory", sessions)
        monkeypatch.setattr(settings, "AUTH_ENABLED", False)
        return engine, sessions
    engine, sessions = asyncio.run(make())
    yield sessions
    asyncio.run(engine.dispose())


def _job(session, *, status="pending", scope=None):
    doc_scope = scope or [100]
    item = ResearchJob(
        id="job-1", dedupe_key="d" * 64, owner_user_id=1,
        question="How many workstations?", document_scope=doc_scope,
        source_versions=[{"document_id": 100, "version_number": 1, "content_hash": "a" * 64}],
        conversation_id=None, conversation_history=[], top_k=5,
        corpus_fingerprint=None, status=status, trace_id="trace-1", created_at=datetime.utcnow(),
    )
    session.add(item)
    return item


def test_research_job_persists_validated_result_and_replayable_answer_events(job_database, monkeypatch):
    sessions = job_database

    class FakeQA:
        def __init__(self, **_kwargs):
            pass

        async def answer(self, **kwargs):
            assert kwargs["provider_stream"] is True
            return {
                "question": kwargs["question"], "answer": "85 workstations [Doc 100, Page 1]",
                "summary": "85 workstations", "citations": [{
                    "document_id": 100, "document_name": "source.pdf", "page_number": 1,
                    "text_snippet": "Total workstations: 85", "source_id": "chunk-1",
                    "source_type": "text", "version_number": 1,
                }], "confidence": 0.8, "trace_id": "trace-1",
            }

    monkeypatch.setattr(research_jobs, "get_vector_store", lambda: object())
    monkeypatch.setattr(research_jobs, "QAChain", FakeQA)

    async def run():
        async with sessions() as session:
            _job(session)
            await session.commit()
        manager = ResearchJobManager(ReadyIndex())
        await manager._run("job-1")
        async with sessions() as session:
            saved = await session.get(ResearchJob, "job-1")
            events = list((await session.scalars(
                __import__("sqlalchemy").select(ResearchJobEvent).where(
                    ResearchJobEvent.job_id == "job-1"
                ).order_by(ResearchJobEvent.id)
            )).all())
            return saved, events

    saved, events = asyncio.run(run())
    assert saved.status == "completed"
    assert saved.question == "How many workstations?"
    assert saved.source_versions[0]["version_number"] == 1
    assert saved.result_json["citations"][0]["document_id"] == 100
    assert [event.event_type for event in events][-2:] == ["answer_token", "completed"]


def test_startup_recovery_resumes_pre_generation_jobs_but_interrupts_running(job_database, monkeypatch):
    sessions = job_database

    async def seed():
        async with sessions() as session:
            session.add_all([
                _job(session, status="pending"),
                ResearchJob(id="job-2", dedupe_key="2" * 64, owner_user_id=1,
                    question="wait", document_scope=[100], source_versions=[], conversation_history=[],
                    top_k=5, status="waiting_for_index", trace_id="t2"),
                ResearchJob(id="job-3", dedupe_key="3" * 64, owner_user_id=1,
                    question="may have called provider", document_scope=[100], source_versions=[],
                    conversation_history=[], top_k=5, status="running", trace_id="t3"),
            ])
            await session.commit()
    asyncio.run(seed())
    submitted = []
    monkeypatch.setattr(ResearchJobManager, "submit", lambda self, job_id: submitted.append(job_id))

    async def run():
        await ResearchJobManager(ReadyIndex()).start()
        async with sessions() as session:
            return {job.id: job.status for job in (await session.scalars(
                __import__("sqlalchemy").select(ResearchJob)
            )).all()}

    statuses = asyncio.run(run())
    assert set(submitted) == {"job-1", "job-2"}
    assert statuses == {"job-1": "pending", "job-2": "pending", "job-3": "interrupted"}


def test_generation_failure_is_safe_and_does_not_persist_partial_answer(job_database, monkeypatch):
    sessions = job_database

    class FailedQA:
        def __init__(self, **_kwargs):
            pass

        async def answer(self, **_kwargs):
            raise RuntimeError("private provider prompt content")

    monkeypatch.setattr(research_jobs, "get_vector_store", lambda: object())
    monkeypatch.setattr(research_jobs, "QAChain", FailedQA)

    async def run():
        async with sessions() as session:
            _job(session)
            await session.commit()
        await ResearchJobManager(ReadyIndex())._run("job-1")
        async with sessions() as session:
            return await session.get(ResearchJob, "job-1")

    saved = asyncio.run(run())
    assert saved.status == "failed"
    assert saved.result_json is None
    assert "private provider" not in saved.safe_error_message


def test_index_waiting_resumes_only_after_matching_catalog_is_ready(job_database, monkeypatch):
    sessions = job_database
    index = WaitingIndex()
    monkeypatch.setattr(research_jobs, "get_vector_store", lambda: object())
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)

    class FakeQA:
        def __init__(self, **_kwargs):
            pass

        async def answer(self, **kwargs):
            assert kwargs["document_ids"] == [100]
            return {"question": kwargs["question"], "answer": "Not established.",
                    "summary": "Not established.", "citations": [], "confidence": 0.0,
                    "trace_id": "trace-1"}

    monkeypatch.setattr(research_jobs, "QAChain", FakeQA)
    async def run():
        async with sessions() as session:
            job = _job(session)
            await session.commit()
            docs = [await session.get(Document, 100)]
        index.expected_hash = research_jobs.DocumentIndexer.catalog_hash_for_documents(docs)
        await ResearchJobManager(index)._run("job-1")
        async with sessions() as session:
            saved = await session.get(ResearchJob, "job-1")
            event_names = list((await session.scalars(
                __import__("sqlalchemy").select(ResearchJobEvent.event_type).where(
                    ResearchJobEvent.job_id == "job-1"
                )
            )).all())
            return saved, event_names
    saved, event_names = asyncio.run(run())
    assert index.states == 1
    assert saved.status == "completed"
    assert "index_waiting" in event_names and "index_ready" in event_names
