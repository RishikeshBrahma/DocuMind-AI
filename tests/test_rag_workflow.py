"""Offline tests for page-aware indexing, retrieval, answering, and comparison."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from groq import APITimeoutError, RateLimitError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.routes import research as research_routes
from app.api.schemas.research import ComparisonResponse
from app.config import settings
from app.database.models import Base, Document
from app.dependencies import get_db
from app.rag.chunker import TextChunker
from app.rag.comparison import PaperComparison
from app.rag.indexer import DocumentIndexer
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
    (tmp_path / "metadata.json").write_text("[]", encoding="utf-8")
    stale = VectorStore(str(tmp_path), FakeEmbeddings())
    assert stale.load() is False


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


def test_qa_insufficient_evidence_does_not_call_model(tmp_path):
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index([])
    client = FakeGroq("unexpected")
    result = asyncio.run(QAChain(Retriever(store), client).answer("unknown fact"))
    assert "do not establish" in result["answer"]
    assert result["citations"] == []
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
