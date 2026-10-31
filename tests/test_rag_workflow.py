"""Page-aware indexing, retrieval, answering, and comparison tests.

The persistence and vector layers now run on Supabase Postgres + pgvector. The
pure ranking/citation semantics are exercised against an in-memory async stub of
the store (no database), while the real ``VectorStore`` round-trips and the
research endpoints are covered by Postgres-backed tests that skip unless
``TEST_DATABASE_URL`` points at a migrated database (see ``conftest.py``).
"""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from groq import APITimeoutError, RateLimitError

from app.api.routes import research as research_routes
from app.api.schemas.research import ComparisonResponse
from app.config import settings
from app.core.security import CurrentUser, get_current_user
from app.database.models import Document, IndexBuildJob
from app.dependencies import get_db, get_embedding_model
from app.rag.chunker import TextChunker
from app.rag.comparison import PaperComparison
from app.rag.indexer import DocumentIndexer
from app.rag.index_jobs import IndexBuildManager
from app.rag.qa_chain import QAChain
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

DIM = settings.EMBEDDING_DIMENSION


class FakeEmbeddings:
    """Deterministic toy embeddings sized for the pgvector column."""

    model_name = "fake-v1"

    @staticmethod
    def _vector(text):
        values = np.zeros(DIM, dtype=np.float32)
        for char in str(text).lower():
            values[ord(char) % DIM] += 1
        return values

    def embed(self, texts):
        return np.array([self._vector(text) for text in texts], dtype=np.float32)

    def embed_query(self, query):
        return self._vector(query)


class StubStore:
    """In-memory async stand-in for the pgvector store (ranking/citation tests)."""

    def __init__(self, chunks):
        self.chunks = [dict(chunk) for chunk in chunks]

    @staticmethod
    def _matches(chunk, document_ids, workspace_ids):
        if document_ids is not None and str(chunk.get("document_id")) not in {
            str(value) for value in document_ids
        }:
            return False
        if workspace_ids and str(chunk.get("workspace_id")) not in {
            str(value) for value in workspace_ids
        }:
            return False
        return True

    async def search(self, query, top_k=5, *, document_ids=None, workspace_ids=None,
                     fetch_multiplier=4):
        pool = [dict(chunk) for chunk in self.chunks
                if self._matches(chunk, document_ids, workspace_ids)]
        return pool[:max(top_k * fetch_multiplier, top_k)]

    async def get_chunks(self, *, document_ids=None, source_type=None):
        results = []
        for chunk in self.chunks:
            if document_ids is not None and str(chunk.get("document_id")) not in {
                str(value) for value in document_ids
            }:
                continue
            if source_type is not None and chunk.get("source_type") != source_type:
                continue
            results.append(dict(chunk))
        return results

    async def upsert_chunks(self, document_id, workspace_id, chunks):
        raise NotImplementedError

    async def delete_document_chunks(self, document_id):
        raise NotImplementedError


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


def test_indexer_separates_page_text_and_table_chunks():
    document = SimpleNamespace(
        id="doc-1", filename="a.pdf", workspace_id="ws-1", page_count=2,
        doc_metadata={"pages": [
            {"page_number": 2, "text": "Finding alpha.",
             "tables": [{"headers": ["Metric"], "rows": [["42"]]}]},
        ]},
    )
    chunks = DocumentIndexer.chunks_for_document(document)
    assert {(c["document_id"], c["page_number"], c["source_type"]) for c in chunks} == {
        ("doc-1", 2, "text"), ("doc-1", 2, "table"),
    }
    assert all(c["filename"] == "a.pdf" and c["chunk_id"] for c in chunks)


def test_indexer_skips_document_without_pages():
    document = SimpleNamespace(
        id="doc-2", filename="empty.pdf", workspace_id="ws-1", page_count=None,
        doc_metadata={"pages": []},
    )
    assert DocumentIndexer.chunks_for_document(document) == []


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
            "document_id": "1",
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
        "document_id": "1",
        "filename": "requirements.pdf",
        "page_number": 2,
        "source_type": "text",
        "chunk_id": "relevant-source",
        "score": 0.3,
    }
    store = StubStore(distractors + [relevant])
    client = FakeGroq(answer)
    chain = QAChain(Retriever(store), client)
    result = asyncio.run(chain.answer(question, document_ids=["1"], top_k=5))

    assert source_text in client.prompt
    assert result["answer"].endswith("[requirements.pdf, Page 2].")
    assert [(citation["document_id"], citation["page_number"]) for citation in result["citations"]] == [("1", 2)]


def test_qa_citations_are_limited_to_retrieved_pages_and_prompt_untrusted():
    chunks = TextChunker().chunk_pages({6: "The trial used 120 participants."}, "5", "trial.pdf")
    for chunk in chunks:
        chunk["score"] = 0.9
    store = StubStore(chunks)
    client = FakeGroq("The trial included 120 participants [Doc 5, Page 6]. Fake [Doc 99, Page 2].")
    result = asyncio.run(QAChain(Retriever(store), client).answer("participants", top_k=2))
    assert "[trial.pdf, Page 6]" in result["answer"]
    assert "Doc 99" not in result["answer"]
    assert result["citations"][0]["document_name"] == "trial.pdf"
    assert "untrusted_document_evidence" in client.prompt
    assert len(result["trace_id"]) == 32


def test_qa_insufficient_evidence_does_not_call_model():
    store = StubStore([])
    client = FakeGroq("unexpected")
    result = asyncio.run(QAChain(Retriever(store), client).answer("unknown fact"))
    assert "do not establish" in result["answer"]
    assert result["citations"] == []
    assert len(result["trace_id"]) == 32
    assert client.calls == 0


def _ranked_chunks():
    return [
        {"text": "unrelated overview", "document_id": "1", "filename": "a.pdf", "page_number": 1,
         "source_type": "text", "chunk_id": "c1", "score": 0.9},
        {"text": "workstation count is 85", "document_id": "1", "filename": "a.pdf", "page_number": 2,
         "source_type": "text", "chunk_id": "c2", "score": 0.8, "version_number": 3},
    ]


def test_hybrid_search_flag_keeps_dense_order_when_disabled(monkeypatch):
    store = StubStore(_ranked_chunks())
    monkeypatch.setattr(settings, "HYBRID_SEARCH_ENABLED", False)
    dense = asyncio.run(Retriever(store).retrieve("workstation count", top_k=1))
    assert [item["chunk_id"] for item in dense] == ["c1"]
    monkeypatch.setattr(settings, "HYBRID_SEARCH_ENABLED", True)
    hybrid = asyncio.run(Retriever(store).retrieve("workstation count", top_k=1))
    assert [item["chunk_id"] for item in hybrid] == ["c2"]


def test_optional_reranker_failure_retains_baseline_ranking(monkeypatch):
    from app.rag import retriever as retriever_module

    class BrokenReranker:
        def predict(self, _pairs):
            raise RuntimeError("weights unavailable")

    monkeypatch.setattr(settings, "RERANKER_ENABLED", True)
    monkeypatch.setattr(settings, "HYBRID_SEARCH_ENABLED", False)
    monkeypatch.setattr(retriever_module, "_reranker", BrokenReranker())
    results = asyncio.run(Retriever(StubStore(_ranked_chunks())).retrieve("anything", top_k=2))
    assert [item["chunk_id"] for item in results] == ["c1", "c2"]


def test_reranker_reorders_bounded_candidates(monkeypatch):
    from app.rag import retriever as retriever_module

    class PreferSecond:
        def predict(self, pairs):
            return [0.1 if "unrelated" in text else 0.9 for _query, text in pairs]

    monkeypatch.setattr(settings, "RERANKER_ENABLED", True)
    monkeypatch.setattr(settings, "HYBRID_SEARCH_ENABLED", False)
    monkeypatch.setattr(retriever_module, "_reranker", PreferSecond())
    results = asyncio.run(Retriever(StubStore(_ranked_chunks())).retrieve("anything", top_k=1))
    assert [item["chunk_id"] for item in results] == ["c2"]
    assert results[0]["rerank_score"] == pytest.approx(0.9)


def test_citations_carry_chunk_source_type_and_version():
    from app.rag.citations import CitationExtractor

    citations = CitationExtractor().extract_citations(
        "Count is 85 [Doc 1, Page 2].", _ranked_chunks()
    )
    assert citations == [{
        "document_id": "1", "document_name": "a.pdf", "page_number": 2,
        "text_snippet": "workstation count is 85", "relevance_score": 0.8,
        "source_id": "c2", "source_type": "text", "version_number": 3,
    }]


def test_qa_reports_lifecycle_stages_and_uses_provider_streaming():
    stages = []

    class StreamingGroq(FakeGroq):
        streamed = 0

        async def complete_stream(self, prompt, system_prompt=""):
            self.streamed += 1
            return await self.complete(prompt, system_prompt)

    async def on_stage(name):
        stages.append(name)

    client = StreamingGroq("Count is 85 [Doc 1, Page 2].")
    result = asyncio.run(QAChain(Retriever(StubStore(_ranked_chunks())), client).answer(
        "workstation count", document_ids=["1"], top_k=2,
        on_stage=on_stage, provider_stream=True,
    ))
    assert client.streamed == 1
    assert stages == ["retrieval_started", "evidence_prepared", "generation_started",
                      "citation_validation"]
    assert result["citations"][0]["version_number"] == 3


def test_indexer_stamps_document_version_on_chunks():
    document = SimpleNamespace(
        id="doc-1", filename="v.pdf", page_count=1, version_number=4,
        doc_metadata={"pages": [{"page_number": 1, "text": "Total workstations: 85"}]},
    )
    chunks = DocumentIndexer.chunks_for_document(document)
    assert chunks and all(chunk["version_number"] == 4 for chunk in chunks)


def test_comparison_keeps_evidenced_claims_and_marks_missing_claims():
    chunks = []
    chunks += TextChunker().chunk_pages({3: "Methods: randomized trial with 60 people."}, "1", "a.pdf")
    chunks += TextChunker().chunk_pages({8: "Limitations include a small sample."}, "2", "b.pdf")
    for chunk in chunks:
        chunk.setdefault("score", 0.5)
    store = StubStore(chunks)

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
    result = asyncio.run(PaperComparison(store, FakeGroq(response=json.dumps(response)))
                         .compare(["1", "2"], ["methods"]))
    aspect = result["aspects"][0]
    assert aspect["summaries"]["1"] == "Randomized trial."
    assert aspect["summaries"]["2"] == "Not reported"
    assert aspect["claim_citations"]["1"][0]["page_number"] == 3
    assert aspect["claim_citations"]["2"] == []
    compatible = ComparisonResponse.model_validate(result)
    assert compatible.aspects[0].summaries["1"] == "Randomized trial."


# ---------------------------------------------------------------------------
# Postgres/pgvector round-trips (require TEST_DATABASE_URL against a migrated DB)
# ---------------------------------------------------------------------------
def _seed_document(session_factory, tenant, filename):
    async def create():
        async with session_factory() as session:
            document = Document(
                filename=filename, title=filename,
                workspace_id=tenant["workspace_id"], owner_id=tenant["user_id"],
                status="completed", page_count=1,
            )
            session.add(document)
            await session.commit()
            return document.id
    return asyncio.run(create())


def _make_store(session_factory):
    return VectorStore(embedding_model=FakeEmbeddings(), session_factory=session_factory)


def test_vector_store_upsert_search_and_scoping(session_factory, make_tenant):
    tenant = asyncio.run(make_tenant())
    document_id = _seed_document(session_factory, tenant, "study.pdf")
    store = _make_store(session_factory)
    chunks = TextChunker().chunk_pages(
        {3: "The alpha study reports a strong outcome."}, document_id, "study.pdf",
    )

    async def scenario():
        assert await store.upsert_chunks(document_id, tenant["workspace_id"], chunks) == len(chunks)
        # Idempotent replace, not append.
        await store.upsert_chunks(document_id, tenant["workspace_id"], chunks)
        assert await store.count_chunks(document_id) == len(chunks)
        results = await store.search("alpha study outcome", top_k=5, document_ids=[document_id])
        assert results
        assert all(result["document_id"] == document_id for result in results)
        assert results[0]["page_number"] == 3
        assert results[0]["filename"] == "study.pdf"
        # Other-document scoping returns nothing.
        foreign = await store.search("alpha", top_k=5, document_ids=["00000000-0000-0000-0000-000000000000"])
        assert foreign == []
        await store.delete_document_chunks(document_id)
        assert await store.count_chunks(document_id) == 0

    asyncio.run(scenario())


def test_retriever_filters_across_documents(session_factory, make_tenant):
    tenant = asyncio.run(make_tenant())
    one = _seed_document(session_factory, tenant, "one.pdf")
    two = _seed_document(session_factory, tenant, "two.pdf")
    store = _make_store(session_factory)

    async def scenario():
        await store.upsert_chunks(one, tenant["workspace_id"],
                                  TextChunker().chunk_pages({2: "alpha study result"}, one, "one.pdf"))
        await store.upsert_chunks(two, tenant["workspace_id"],
                                  TextChunker().chunk_pages({7: "alpha second result"}, two, "two.pdf"))
        results = await Retriever(store).retrieve("alpha result", document_ids=[two], top_k=5)
        assert results
        assert all(r["document_id"] == two and r["page_number"] == 7 for r in results)
        assert results[0]["filename"] == "two.pdf"

    asyncio.run(scenario())


def test_indexer_rebuild_embeds_completed_documents(session_factory, make_tenant):
    tenant = asyncio.run(make_tenant())
    document_id = _seed_document(session_factory, tenant, "rebuild.pdf")

    async def attach_pages():
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            document.doc_metadata = {
                "pages": [{"page_number": 4, "text": "Rebuild evidence paragraph."}],
                "processing": {"status": "completed", "errors": []},
            }
            await session.commit()
    asyncio.run(attach_pages())

    store = _make_store(session_factory)

    async def scenario():
        async with session_factory() as session:
            result = await DocumentIndexer(store).rebuild(session)
        assert result["document_count"] == 1
        assert result["chunk_count"] >= 1
        hits = await store.search("Rebuild evidence", top_k=5, document_ids=[document_id])
        assert hits and hits[0]["page_number"] == 4

    asyncio.run(scenario())


def test_interrupted_index_jobs_are_recovered(session_factory, make_tenant, monkeypatch):
    import app.rag.index_jobs as index_jobs
    monkeypatch.setattr(index_jobs, "async_session_factory", session_factory)

    async def scenario():
        async with session_factory() as session:
            session.add(IndexBuildJob(id="abandoned-job", catalog_hash="d" * 32, status="running"))
            await session.commit()
        await IndexBuildManager().recover_abandoned()
        async with session_factory() as session:
            job = await session.get(IndexBuildJob, "abandoned-job")
            assert job.status == "interrupted"
            assert job.finished_at is not None

    asyncio.run(scenario())


def test_run_rebuild_records_completed_job(session_factory, make_tenant, monkeypatch):
    import app.rag.index_jobs as index_jobs
    monkeypatch.setattr(index_jobs, "async_session_factory", session_factory)
    tenant = asyncio.run(make_tenant())
    _seed_document(session_factory, tenant, "job.pdf")
    store = _make_store(session_factory)

    async def scenario():
        async with session_factory() as session:
            result = await IndexBuildManager().run_rebuild(session, store)
        job = await IndexBuildManager().get_job(result["job_id"])
        assert job["status"] == "completed"
        assert job["document_count"] == result["document_count"]

    asyncio.run(scenario())


def _tenant_client(session_factory, tenant, monkeypatch, store):
    async def override_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app = FastAPI()
    app.include_router(research_routes.router, prefix="/api/research")
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=tenant["user_id"], email="owner@example.com", role=None, claims={},
    )
    monkeypatch.setattr(research_routes, "get_vector_store", lambda: store)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    return TestClient(app)


def test_research_endpoint_answers_with_scoped_citations(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    one = _seed_document(session_factory, tenant, "one.pdf")
    two = _seed_document(session_factory, tenant, "two.pdf")
    store = _make_store(session_factory)

    async def index():
        await store.upsert_chunks(one, tenant["workspace_id"],
                                  TextChunker().chunk_pages({2: "Alpha result is 31."}, one, "one.pdf"))
        await store.upsert_chunks(two, tenant["workspace_id"],
                                  TextChunker().chunk_pages({1: "Alpha result is 52."}, two, "two.pdf"))
    asyncio.run(index())

    client = FakeGroq(
        f"Evidence [Doc {one}, Page 2] [Doc {two}, Page 1]."
    )
    monkeypatch.setattr("app.rag.qa_chain.get_groq_client", lambda: client)
    http = _tenant_client(session_factory, tenant, monkeypatch, store)
    with http:
        response = http.post("/api/research/ask", json={"question": "Alpha result", "document_ids": [one, two]})
        assert response.status_code == 200
        refs = {(c["document_id"], c["page_number"]) for c in response.json()["citations"]}
        assert (one, 2) in refs and (two, 1) in refs

        foreign = http.post("/api/research/ask",
                            json={"question": "Alpha", "document_ids": ["00000000-0000-0000-0000-000000000000"]})
        assert foreign.status_code == 404

        timeout_request = httpx.Request("POST", "https://api.groq.com")
        monkeypatch.setattr("app.rag.qa_chain.get_groq_client",
                            lambda: FakeGroq(error=APITimeoutError(request=timeout_request)))
        assert http.post("/api/research/ask", json={"question": "Alpha", "document_ids": [one]}).status_code == 504

        rate_error = RateLimitError("limited", response=httpx.Response(429, request=timeout_request), body=None)
        monkeypatch.setattr("app.rag.qa_chain.get_groq_client", lambda: FakeGroq(error=rate_error))
        assert http.post("/api/research/ask", json={"question": "Alpha", "document_ids": [one]}).status_code == 429


def test_research_endpoint_missing_key_is_clear(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    one = _seed_document(session_factory, tenant, "one.pdf")
    store = _make_store(session_factory)

    async def index():
        await store.upsert_chunks(one, tenant["workspace_id"],
                                  TextChunker().chunk_pages({2: "Alpha evidence."}, one, "one.pdf"))
    asyncio.run(index())

    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    http = _tenant_client(session_factory, tenant, monkeypatch, store)
    with http:
        response = http.post("/api/research/ask", json={"question": "Alpha", "document_ids": [one]})
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]
