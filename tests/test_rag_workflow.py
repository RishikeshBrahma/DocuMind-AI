"""Offline tests for page-aware indexing, retrieval, answering, and comparison."""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from groq import APITimeoutError, RateLimitError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy import select
from sqlalchemy.pool import NullPool

from app.api.routes import research as research_routes
from app.api.schemas.research import ComparisonResponse
from app.config import settings
from app.database.models import Base, Document, IndexBuildJob
from app.dependencies import get_db, get_embedding_model
from app.rag.chunker import TextChunker
from app.rag.comparison import PaperComparison
from app.rag.indexer import DocumentIndexer
from app.rag.index_jobs import IndexBuildManager
from app.rag.qa_chain import QAChain
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore


class FakeEmbeddings:
    model_name = "fake-v1"

    @staticmethod
    def _vector(text):
        values = np.zeros(8, dtype=np.float32)
        for char in text.lower():
            values[ord(char) % len(values)] += 1
        return values

    def embed(self, texts):
        return np.array([self._vector(text) for text in texts], dtype=np.float32)

    def embed_query(self, query):
        return self._vector(query)


def test_chunker_preserves_page_filename_source_and_stable_chunk_id():
    chunker = TextChunker(chunk_size=80, chunk_overlap=10)
    first = chunker.chunk_pages({4: "Results are shown in Table 2."}, 9, "study.pdf", "table")
    repeated = chunker.chunk_pages({4: "Results are shown in Table 2."}, 9, "study.pdf", "table")
    assert first[0]["page_number"] == 4
    assert first[0]["filename"] == "study.pdf"
    assert first[0]["source_type"] == "table"
    assert first[0]["chunk_id"] == repeated[0]["chunk_id"]


def test_embedding_model_is_reused_across_request_scoped_vector_stores(monkeypatch):
    from app import dependencies

    instances = []

    class Model:
        def __init__(self):
            instances.append(self)

    get_embedding_model.cache_clear()
    monkeypatch.setattr(dependencies, "EmbeddingModel", Model)
    try:
        first = get_embedding_model()
        second = get_embedding_model()
        assert first is second
        assert len(instances) == 1
    finally:
        get_embedding_model.cache_clear()


def test_indexer_separates_page_text_and_table_and_skips_failed_and_ambiguous_legacy():
    docs = [
        SimpleNamespace(id=1, filename="a.pdf", status="completed", page_count=2,
                        processed_text="whole file", metadata_json={"pages": [
                            {"page_number": 2, "text": "Finding alpha.", "tables": [
                                {"headers": ["Metric"], "rows": [["42"]]}]},
                        ], "processing": {"status": "completed", "errors": []}}),
        SimpleNamespace(id=2, filename="failed.pdf", status="failed", page_count=1,
                        processed_text="no", metadata_json={"processing": {"errors": ["bad"]}}),
        SimpleNamespace(id=3, filename="legacy.pdf", status="completed", page_count=4,
                        processed_text="ambiguous", metadata_json={"processing": {"status": "completed"}}),
    ]
    chunks, catalog = DocumentIndexer.chunks_for_documents(docs)
    assert {(c["document_id"], c["page_number"], c["source_type"]) for c in chunks} == {
        (1, 2, "text"), (1, 2, "table")
    }
    assert all(c["filename"] == "a.pdf" and c["chunk_id"] for c in chunks)
    assert catalog


def test_vector_store_idempotent_save_load_and_corruption_recovery(tmp_path):
    chunks = TextChunker().chunk_pages({3: "Page evidence."}, 1, "paper.pdf")
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks, catalog_hash="catalog-a")
    store.save()
    store.build_index(chunks, catalog_hash="catalog-a")  # replace, don't append
    store.save()
    loaded = VectorStore(str(tmp_path), FakeEmbeddings())
    assert loaded.load() is True
    assert len(loaded.metadata) == 1
    assert loaded.search("Page evidence", top_k=10)[0]["page_number"] == 3
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    (tmp_path / manifest["metadata_file"]).write_text("[]", encoding="utf-8")
    stale = VectorStore(str(tmp_path), FakeEmbeddings())
    assert stale.load() is False


def test_failed_snapshot_commit_keeps_last_disk_generation(tmp_path, monkeypatch):
    chunks = TextChunker().chunk_pages({1: "Known good evidence."}, 1, "good.pdf")
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks, catalog_hash="good-catalog")
    store.save()

    replacement = TextChunker().chunk_pages({1: "Uncommitted replacement."}, 2, "new.pdf")
    store.build_index(replacement, catalog_hash="new-catalog")
    original_replace = __import__("os").replace

    def fail_manifest_commit(source, destination):
        if str(destination).endswith("manifest.json"):
            raise OSError("simulated pointer publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr("app.rag.vector_store.os.replace", fail_manifest_commit)
    with pytest.raises(OSError, match="pointer publication"):
        store.save()
    restored = VectorStore(str(tmp_path), FakeEmbeddings())
    assert restored.load()
    assert restored.catalog_hash == "good-catalog"
    assert restored.metadata[0]["text"] == "Known good evidence."


def test_missing_index_and_empty_corpus_are_safe(tmp_path):
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index([], catalog_hash="empty")
    store.save()
    reloaded = VectorStore(str(tmp_path), FakeEmbeddings())
    assert reloaded.load() is True
    assert reloaded.search("question") == []


def test_retrieval_filters_across_documents_and_keeps_actual_pages(tmp_path):
    chunks = []
    chunks += TextChunker().chunk_pages({2: "alpha study result"}, 1, "one.pdf")
    chunks += TextChunker().chunk_pages({7: "alpha second result"}, 2, "two.pdf")
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks)
    results = Retriever(store).retrieve("alpha result", document_ids=[2], top_k=5)
    assert results
    assert all(result["document_id"] == 2 and result["page_number"] == 7 for result in results)
    assert results[0]["filename"] == "two.pdf"


@pytest.mark.parametrize(
    ("question", "source_text", "answer"),
    [
        (
            "How can owners and brokers submit listings?",
            "FR-01 A seller or broker can submit a listing through WhatsApp or a responsive web form.",
            "Owners and brokers can submit listings through WhatsApp or a responsive web form [Doc 1, Page 2].",
        ),
        (
            "Which land-area units are supported and what original information must be retained?",
            "FR-06 Support area display and conversion for acres, hectares and selected local units; retain original value/unit.",
            "The supported units are acres, hectares, and selected local units; retain the original value and unit [Doc 1, Page 2].",
        ),
    ],
)
def test_hybrid_retrieval_recovers_supported_evidence_and_validates_citation(
    question, source_text, answer,
):
    """Exact source terms recover a passage ranked below dense top-k, then cite safely."""
    distractors = [
        {
            "text": f"General listing administration and map interface discussion {number}.",
            "document_id": 1,
            "filename": "requirements.pdf",
            "page_number": number + 2,
            "source_type": "text",
            "chunk_id": f"distractor-{number}",
            "score": 0.9 - number * 0.01,
        }
        for number in range(6)
    ]
    relevant = {
        "text": source_text,
        "document_id": 1,
        "filename": "requirements.pdf",
        "page_number": 2,
        "source_type": "text",
        "chunk_id": "relevant-source",
        "score": 0.3,
    }

    class RankedStore:
        loaded = True
        metadata = distractors + [relevant]

        def search(self, query, top_k):
            return [dict(item) for item in self.metadata[:top_k]]

    class AnswerClient:
        async def complete(self, prompt, system_prompt=""):
            self.prompt = prompt
            return answer

    client = AnswerClient()
    chain = QAChain(Retriever(RankedStore()), client)
    result = asyncio.run(chain.answer(question, document_ids=[1], top_k=5))

    assert source_text in client.prompt
    assert result["answer"].endswith("[requirements.pdf, Page 2].")
    assert [(citation["document_id"], citation["page_number"]) for citation in result["citations"]] == [(1, 2)]


class FakeGroq:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0
        self.prompt = ""

    async def complete(self, prompt, system_prompt=""):
        self.calls += 1
        self.prompt = prompt
        if self.error:
            raise self.error
        return self.response

    async def complete_json(self, prompt, system_prompt=""):
        return await self.complete(prompt, system_prompt)


def test_qa_citations_are_limited_to_retrieved_pages_and_prompt_untrusted(tmp_path):
    chunks = TextChunker().chunk_pages({6: "The trial used 120 participants."}, 5, "trial.pdf")
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks)
    client = FakeGroq("The trial included 120 participants [Doc 5, Page 6]. Fake [Doc 99, Page 2].")
    result = asyncio.run(QAChain(Retriever(store), client).answer("participants", top_k=2))
    assert "[trial.pdf, Page 6]" in result["answer"]
    assert "Doc 99" not in result["answer"]
    assert result["citations"][0]["document_name"] == "trial.pdf"
    assert "untrusted_document_evidence" in client.prompt
    assert len(result["trace_id"]) == 32


def test_qa_insufficient_evidence_does_not_call_model(tmp_path):
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index([])
    client = FakeGroq("unexpected")
    result = asyncio.run(QAChain(Retriever(store), client).answer("unknown fact"))
    assert "do not establish" in result["answer"]
    assert result["citations"] == []
    assert len(result["trace_id"]) == 32
    assert client.calls == 0


def test_comparison_keeps_evidenced_claims_and_marks_missing_claims(tmp_path):
    chunks = []
    chunks += TextChunker().chunk_pages({3: "Methods: randomized trial with 60 people."}, 1, "a.pdf")
    chunks += TextChunker().chunk_pages({8: "Limitations include a small sample."}, 2, "b.pdf")
    store = VectorStore(str(tmp_path), FakeEmbeddings())

    # Retrieval uses lexical-ish toy vectors; each query will return the best chunk for each doc.
    store.build_index(chunks)
    response = {
        "aspects": [{
            "aspect": "methods",
            "summaries": {
                "1": {"claim": "Randomized trial.", "source_ids": ["S1"]},
                "2": {"claim": "Unsupported method.", "source_ids": ["INVALID"]},
            },
            "similarities": [], "differences": [],
        }]
    }
    result = asyncio.run(PaperComparison(store, FakeGroq(response=__import__("json").dumps(response))
                       ).compare([1, 2], ["methods"]))
    aspect = result["aspects"][0]
    assert aspect["summaries"][1] == "Randomized trial."
    assert aspect["summaries"][2] == "Not reported"
    assert aspect["claim_citations"]["1"][0]["page_number"] == 3
    assert aspect["claim_citations"]["2"] == []
    compatible = ComparisonResponse.model_validate(result)
    assert compatible.aspects[0].summaries[1] == "Randomized trial."


@pytest.fixture
def rag_factory(tmp_path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'rag.sqlite'}", poolclass=NullPool
    )
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def create_tables():
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    asyncio.run(create_tables())
    yield factory
    asyncio.run(engine.dispose())


def insert_docs(factory):
    async def create():
        async with factory() as db:
            docs = [
                Document(filename="one.pdf", file_path="unused", status="completed",
                         page_count=2, processed_text="page contents",
                         metadata_json={"pages": [{"page_number": 2, "text": "Alpha result is 31."}],
                                        "processing": {"status": "completed", "errors": []}}),
                Document(filename="two.pdf", file_path="unused", status="completed",
                         page_count=1, processed_text="page contents",
                         metadata_json={"pages": [{"page_number": 1, "text": "Alpha result is 52."}],
                                        "processing": {"status": "completed", "errors": []}}),
                Document(filename="bad.pdf", file_path="unused", status="failed",
                         page_count=1, processed_text="failed text",
                         metadata_json={"pages": [{"page_number": 1, "text": "failed text"}],
                                        "processing": {"status": "failed", "errors": ["parse"]}}),
            ]
            db.add_all(docs)
            await db.commit()
            return [doc.id for doc in docs]
    return asyncio.run(create())


def test_ensure_current_rebuilds_missing_and_stale_catalog_and_removes_deleted_docs(rag_factory, tmp_path):
    from app.rag.indexer import DocumentIndexer

    ids = insert_docs(rag_factory)
    store = VectorStore(str(tmp_path / "index"), FakeEmbeddings())

    async def run():
        async with rag_factory() as db:
            indexer = DocumentIndexer(store)
            first = await indexer.ensure_current(db)
            second = await indexer.ensure_current(db)
            assert first["rebuilt"] is True
            assert second["rebuilt"] is False
            assert first["document_count"] == 2
            assert all(c["document_id"] != ids[2] for c in store.metadata)
            doc = await db.get(Document, ids[0])
            doc.filename = "one-renamed.pdf"
            await db.flush()
            renamed = await indexer.ensure_current(db)
            assert renamed["rebuilt"] is True
            assert all(
                chunk["filename"] == "one-renamed.pdf"
                for chunk in store.metadata if chunk["document_id"] == ids[0]
            )
            doc.metadata_json = {"pages": [{"page_number": 9, "text": "Changed source."}],
                                 "processing": {"status": "completed", "errors": []}}
            await db.flush()
            changed = await indexer.ensure_current(db)
            assert changed["rebuilt"] is True
            assert any(c["page_number"] == 9 for c in store.metadata)
            await db.delete(await db.get(Document, ids[1]))
            removed = await indexer.ensure_current(db)
            assert removed["rebuilt"] is True
            assert all(c["document_id"] != ids[1] for c in store.metadata)

    asyncio.run(run())


@pytest.mark.asyncio
async def test_background_index_jobs_coalesce_and_leave_asgi_loop_responsive(tmp_path, monkeypatch):
    import app.rag.index_jobs as index_jobs
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'jobs.sqlite'}", poolclass=NullPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    job_factory = async_sessionmaker(engine, expire_on_commit=False)

    monkeypatch.setattr(index_jobs, "async_session_factory", job_factory)
    entered, release = Event(), Event()
    catalog = None

    def slow_build(self, documents, started=None):
        entered.set()
        assert release.wait(timeout=5)
        return {"catalog_hash": catalog, "document_count": 1, "chunk_count": 1, "rebuilt": True}

    monkeypatch.setattr(DocumentIndexer, "ensure_current_documents", slow_build)
    documents = [SimpleNamespace(
        id=1, filename="slow.pdf", status="completed", page_count=1,
        processed_text="safe synthetic source",
        metadata_json={"pages": [{"page_number": 1, "text": "safe synthetic source"}],
                       "processing": {"status": "completed", "errors": []}},
    )]
    catalog = DocumentIndexer.catalog_hash_for_documents(documents)
    store = VectorStore(str(tmp_path / "queued-index"), FakeEmbeddings())
    manager = IndexBuildManager()

    async def scenario():
        first = await manager.ready_or_enqueue(documents, store)
        assert first["status"] == "pending"
        task = next(iter(manager._tasks))
        assert await asyncio.to_thread(entered.wait, 3)

        second = await manager.ready_or_enqueue(documents, store)
        assert second["job_id"] == first["job_id"]
        job = await manager.get_job(first["job_id"])
        assert job["status"] == "running"

        from app.main import health_check
        assert (await asyncio.wait_for(health_check(), timeout=0.5))["status"] == "healthy"
        release.set()
        await task
        assert (await manager.get_job(first["job_id"]))["status"] == "completed"

    try:
        await scenario()
    finally:
        release.set()
        await engine.dispose()


@pytest.mark.asyncio
async def test_interrupted_index_jobs_are_recoverably_detected(tmp_path, monkeypatch):
    import app.rag.index_jobs as index_jobs
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'recovery.sqlite'}", poolclass=NullPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    job_factory = async_sessionmaker(engine, expire_on_commit=False)

    monkeypatch.setattr(index_jobs, "async_session_factory", job_factory)

    async with job_factory() as session:
        session.add(IndexBuildJob(id="abandoned-job", catalog_hash="d" * 64, status="running"))
        await session.commit()
    manager = IndexBuildManager()
    await manager.start()
    async with job_factory() as session:
        job = await session.get(IndexBuildJob, "abandoned-job")
        assert job.status == "interrupted"
        assert job.finished_at is not None
    await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_managers_coalesce_same_catalog_through_database_constraint(tmp_path, monkeypatch):
    import app.rag.index_jobs as index_jobs
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'coalesce.sqlite'}", poolclass=NullPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(index_jobs, "async_session_factory", factory)
    entered, release = Event(), Event()
    catalog = None

    def wait_build(self, documents, started=None):
        entered.set()
        assert release.wait(timeout=5)
        return {"catalog_hash": catalog, "document_count": 1, "chunk_count": 1}
    monkeypatch.setattr(DocumentIndexer, "ensure_current_documents", wait_build)
    documents = [SimpleNamespace(
        id=909, filename="synthetic.pdf", status="completed", page_count=1,
        processed_text="synthetic concurrent index text",
        metadata_json={"pages": [{"page_number": 1, "text": "synthetic concurrent index text"}],
                       "processing": {"status": "completed", "errors": []}},
    )]
    catalog = DocumentIndexer.catalog_hash_for_documents(documents)
    store_a, store_b = VectorStore(str(tmp_path / "index-a"), FakeEmbeddings()), VectorStore(str(tmp_path / "index-b"), FakeEmbeddings())
    for store in (store_a, store_b):
        store.loaded, store.catalog_hash = True, "stale"
    first_manager, second_manager = IndexBuildManager(), IndexBuildManager()
    try:
        first, second = await asyncio.gather(
            first_manager.ready_or_enqueue(documents, store_a, user_id=1),
            second_manager.ready_or_enqueue(documents, store_b, user_id=2),
        )
        assert first["status"] == second["status"] == "pending"
        assert first["job_id"] == second["job_id"]
        assert await asyncio.to_thread(entered.wait, 3)
        async with factory() as session:
            jobs = (await session.scalars(select(IndexBuildJob).where(IndexBuildJob.status.in_(["pending", "running"])))).all()
            assert len(jobs) == 1
            assert set(jobs[0].authorized_user_ids) == {1, 2}
        release.set()
        for manager in (first_manager, second_manager):
            if manager._tasks:
                await asyncio.gather(*tuple(manager._tasks))
    finally:
        release.set()
        await engine.dispose()


@pytest.mark.asyncio
async def test_live_runtime_lease_prevents_startup_recovery_of_active_job(tmp_path, monkeypatch):
    import app.rag.index_jobs as index_jobs
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'lease.sqlite'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(index_jobs, "async_session_factory", factory)
    owner_manager = IndexBuildManager()
    await owner_manager.start()
    async with factory() as session:
        session.add(IndexBuildJob(id="live-job", catalog_hash="e" * 64, status="running"))
        await session.commit()
    with pytest.raises(RuntimeError, match="one API worker"):
        await IndexBuildManager().start()
    async with factory() as session:
        job = await session.get(IndexBuildJob, "live-job")
        assert job.status == "running" and job.finished_at is None
    await owner_manager.shutdown()
    await engine.dispose()


def test_pid_liveness_check_handles_current_and_missing_processes():
    import os

    assert IndexBuildManager._pid_is_alive(os.getpid()) is True
    assert IndexBuildManager._pid_is_alive(0x7FFFFFFF) is False


def test_unchanged_index_checks_hash_before_generating_chunks(tmp_path, monkeypatch):
    docs = [
        SimpleNamespace(
            id=1, filename="one.pdf", status="completed", page_count=2,
            processed_text="page contents",
            metadata_json={"pages": [{"page_number": 2, "text": "Alpha result is 31."}],
                           "processing": {"status": "completed", "errors": []}},
        ),
        SimpleNamespace(
            id=2, filename="two.pdf", status="completed", page_count=1,
            processed_text="page contents",
            metadata_json={"pages": [{"page_number": 1, "text": "Alpha result is 52."}],
                           "processing": {"status": "completed", "errors": []}},
        ),
    ]

    async def list_documents(_repository):
        return docs

    monkeypatch.setattr("app.database.repositories.DocumentRepository.list_documents", list_documents)
    class CountingEmbeddings(FakeEmbeddings):
        calls = 0

        def embed(self, texts):
            self.calls += 1
            return super().embed(texts)

    embeddings = CountingEmbeddings()
    store = VectorStore(str(tmp_path / "cached-index"), embeddings)
    build_calls = []
    original_build = store.build_index

    def counted_build(*args, **kwargs):
        build_calls.append(1)
        return original_build(*args, **kwargs)

    monkeypatch.setattr(store, "build_index", counted_build)
    original = TextChunker.chunk_pages
    generated = []

    def counted(self, *args, **kwargs):
        generated.append(kwargs.get("document_id"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TextChunker, "chunk_pages", counted)

    def run_immediate(coroutine):
        with pytest.raises(StopIteration) as completed:
            coroutine.send(None)
        return completed.value.value

    indexer = DocumentIndexer(store)
    first = run_immediate(indexer.ensure_current(SimpleNamespace()))
    cold_results = store.search("Alpha result", top_k=5)
    cold_count = len(generated)
    second = run_immediate(indexer.ensure_current(SimpleNamespace()))
    assert first["rebuilt"] is True
    assert second["rebuilt"] is False
    assert len(generated) == cold_count
    assert embeddings.calls == 1
    assert len(build_calls) == 1
    assert second["chunk_generation_ms"] == 0.0
    assert second["chunk_count"] == len(store.metadata)
    assert {chunk["document_id"] for chunk in store.metadata} == {1, 2}
    warm_store = VectorStore(str(tmp_path / "cached-index"), FakeEmbeddings())
    assert warm_store.load()
    warm_results = warm_store.search("Alpha result", top_k=5)
    evidence_fields = (
        "document_id", "filename", "page_number", "source_type", "chunk_id", "text", "score"
    )
    assert [tuple(result.get(key) for key in evidence_fields) for result in cold_results] == [
        tuple(result.get(key) for key in evidence_fields) for result in warm_results
    ]


def test_chunking_configuration_change_invalidates_persisted_index(tmp_path, monkeypatch):
    docs = [SimpleNamespace(
        id=1, filename="one.pdf", status="completed", page_count=1,
        processed_text="source", metadata_json={
            "pages": [{"page_number": 1, "text": "A" * 900}],
            "processing": {"status": "completed", "errors": []},
        },
    )]

    async def list_documents(_repository):
        return docs

    monkeypatch.setattr("app.database.repositories.DocumentRepository.list_documents", list_documents)
    store = VectorStore(str(tmp_path / "config-index"), FakeEmbeddings())
    original_init = TextChunker.__init__
    chunk_size = [512]

    def configured_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.chunk_size = chunk_size[0]

    monkeypatch.setattr(TextChunker, "__init__", configured_init)

    def run_immediate(coroutine):
        with pytest.raises(StopIteration) as completed:
            coroutine.send(None)
        return completed.value.value

    indexer = DocumentIndexer(store)
    first = run_immediate(indexer.ensure_current(SimpleNamespace()))
    chunk_size[0] = 300
    changed = run_immediate(indexer.ensure_current(SimpleNamespace()))
    assert first["rebuilt"] is True
    assert changed["rebuilt"] is True
    assert changed["catalog_hash"] != first["catalog_hash"]
    assert {chunk["document_id"] for chunk in store.metadata} == {1}


def test_failed_embedding_build_keeps_the_previous_index_snapshot(tmp_path):
    store = VectorStore(str(tmp_path / "atomic-index"), FakeEmbeddings())
    initial = TextChunker().chunk_pages({1: "Old indexed evidence."}, 1, "old.pdf")
    store.build_index(initial, catalog_hash="old-catalog")
    old_index, old_metadata, old_hash = store.index, list(store.metadata), store.catalog_hash

    class FailingEmbeddings(FakeEmbeddings):
        def embed(self, texts):
            raise RuntimeError("offline embedding failure")

    store.embedding_model = FailingEmbeddings()
    replacement = TextChunker().chunk_pages({1: "Replacement evidence."}, 2, "new.pdf")
    with pytest.raises(RuntimeError, match="offline embedding failure"):
        store.build_index(replacement, catalog_hash="new-catalog")

    assert store.index is old_index
    assert store.metadata == old_metadata
    assert store.catalog_hash == old_hash


def test_concurrent_index_requests_publish_one_consistent_snapshot(tmp_path, monkeypatch):
    docs = [SimpleNamespace(
        id=1, filename="one.pdf", status="completed", page_count=1,
        processed_text="source", metadata_json={
            "pages": [{"page_number": 1, "text": "Concurrent index evidence."}],
            "processing": {"status": "completed", "errors": []},
        },
    )]
    callers = Barrier(2)

    async def list_documents(_repository):
        callers.wait(timeout=10)
        return docs

    monkeypatch.setattr("app.database.repositories.DocumentRepository.list_documents", list_documents)
    original = TextChunker.chunk_pages
    generated = []

    def counted(self, *args, **kwargs):
        generated.append(kwargs.get("document_id"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TextChunker, "chunk_pages", counted)
    index_dir = str(tmp_path / "concurrent-index")
    stores = [VectorStore(index_dir, FakeEmbeddings()) for _ in range(2)]
    builds = []
    for store in stores:
        original_build = store.build_index

        def counted_build(*args, _build=original_build, **kwargs):
            builds.append(1)
            return _build(*args, **kwargs)

        monkeypatch.setattr(store, "build_index", counted_build)

    def run_immediate(coroutine):
        with pytest.raises(StopIteration) as completed:
            coroutine.send(None)
        return completed.value.value

    def prepare(store):
        return run_immediate(DocumentIndexer(store).ensure_current(SimpleNamespace()))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(prepare, stores))

    assert sorted(result["rebuilt"] for result in results) == [False, True]
    assert len(builds) == 1
    assert len(generated) == 2  # one text and one empty table source call
    loaded = VectorStore(index_dir, FakeEmbeddings())
    assert loaded.load()
    assert loaded.catalog_hash == results[0]["catalog_hash"] == results[1]["catalog_hash"]
    assert len(loaded.metadata) == 1


def test_research_endpoint_returns_multiple_document_page_evidence_and_handles_provider_errors(
    rag_factory, tmp_path, monkeypatch
):
    ids = insert_docs(rag_factory)
    store = VectorStore(str(tmp_path / "api-index"), FakeEmbeddings())

    async def override_db():
        async with rag_factory() as session:
            yield session

    async def ready_index(self, db):
        return {"rebuilt": False, "document_count": 2, "chunk_count": 2}

    app = FastAPI()
    app.include_router(research_routes.router, prefix="/api/research")
    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr(research_routes, "get_vector_store", lambda: store)
    monkeypatch.setattr(research_routes.DocumentIndexer, "ensure_current", ready_index)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    client = FakeGroq(
        f"Evidence supports both values [Doc {ids[0]}, Page 2] [Doc {ids[1]}, Page 1]."
    )
    monkeypatch.setattr("app.rag.qa_chain.get_groq_client", lambda: client)
    chunks = []
    chunks += TextChunker().chunk_pages({2: "Alpha result is 31."}, ids[0], "one.pdf")
    chunks += TextChunker().chunk_pages({1: "Alpha result is 52."}, ids[1], "two.pdf")
    store.build_index(chunks)

    with TestClient(app) as http:
        response = http.post("/api/research/ask", json={"question": "Alpha result", "document_ids": ids[:2]})
        assert response.status_code == 200
        refs = {(c["document_id"], c["page_number"]) for c in response.json()["citations"]}
        assert (ids[0], 2) in refs and (ids[1], 1) in refs
        unprocessed = http.post("/api/research/ask", json={"question": "Alpha", "document_ids": [ids[2]]})
        assert unprocessed.status_code == 422
        missing = http.post("/api/research/ask", json={"question": "Alpha", "document_ids": [99999]})
        assert missing.status_code == 404

        from app.rag.qa_chain import get_groq_client as _unused

        timeout_request = httpx.Request("POST", "https://api.groq.com")
        monkeypatch.setattr("app.rag.qa_chain.get_groq_client",
                            lambda: FakeGroq(error=APITimeoutError(request=timeout_request)))
        timed_out = http.post("/api/research/ask", json={"question": "Alpha", "document_ids": ids[:2]})
        assert timed_out.status_code == 504

        rate_error = RateLimitError("limited", response=httpx.Response(429, request=timeout_request), body=None)
        monkeypatch.setattr("app.rag.qa_chain.get_groq_client", lambda: FakeGroq(error=rate_error))
        limited = http.post("/api/research/ask", json={"question": "Alpha", "document_ids": ids[:2]})
        assert limited.status_code == 429


def test_research_endpoint_missing_key_is_clear(rag_factory, tmp_path, monkeypatch):
    ids = insert_docs(rag_factory)
    store = VectorStore(str(tmp_path / "missing-key-index"), FakeEmbeddings())

    async def override_db():
        async with rag_factory() as session:
            yield session

    async def ready_index(self, db):
        return {"rebuilt": False, "document_count": 2, "chunk_count": 2}

    app = FastAPI()
    app.include_router(research_routes.router, prefix="/api/research")
    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr(research_routes, "get_vector_store", lambda: store)
    monkeypatch.setattr(research_routes.DocumentIndexer, "ensure_current", ready_index)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    store.build_index(TextChunker().chunk_pages({2: "Alpha evidence."}, ids[0], "one.pdf"))
    with TestClient(app) as http:
        response = http.post("/api/research/ask", json={"question": "Alpha", "document_ids": [ids[0]]})
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_research_returns_traceable_pending_state_without_querying_stale_index(
    rag_factory, tmp_path, monkeypatch
):
    ids = insert_docs(rag_factory)
    store = VectorStore(str(tmp_path / "pending-index"), FakeEmbeddings())
    requested = {}

    async def override_db():
        async with rag_factory() as session:
            yield session

    class PendingManager:
        async def ready_or_enqueue(self, documents, vector_store):
            requested["documents"] = documents
            requested["vector_store"] = vector_store
            return {"status": "pending", "job_id": "job-12", "catalog_hash": "f" * 64}

    app = FastAPI()
    app.state.index_build_manager = PendingManager()
    app.include_router(research_routes.router, prefix="/api/research")
    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr(research_routes, "get_vector_store", lambda: store)
    monkeypatch.setattr(
        QAChain, "answer", lambda *args, **kwargs: pytest.fail("stale-index QA must not run")
    )

    with TestClient(app) as http:
        response = http.post("/api/research/ask", json={
            "question": "What is the new value?", "document_ids": [ids[0]], "top_k": 4,
        })
    assert response.status_code == 202
    assert response.json()["job_id"] == "job-12"
    assert response.json()["catalog_hash"] == "f" * 64
    assert response.json()["status_url"] == "/api/research/index-jobs/job-12"
    assert requested["documents"]
