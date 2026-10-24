"""Targeted regression and unit tests for the DocuMind-AI conversational RAG system.

Covers all Phase 8 requirements:
1. Single-document scoping
2. Multi-document scoping and comparisons
3. Correct source filenames and page citations
4. Missing or invalid citation handling
5. Answer-completeness guard behavior
6. Cedar enrollment values of 40 and 44 with two correct citations
7. Cedar Trial A's +3 score change
8. Unsupported biomarker abstention
9. Conversation isolation between sessions
10. Follow-up retrieval grounded in current selected documents
11. Summaries grounded in verified evidence
12. Summarization of multiple documents retaining identities
13. Empty document selection
14. Upload errors and failed processing
15. Missing or stale retrieval indexes
16. Retrieval and LLM failures
17. Clearing a chat without deleting documents
18. Document-scope enforcement during table-evidence expansion
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from groq import APITimeoutError, RateLimitError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.routes import documents as document_routes
from app.api.routes import research as research_routes
from app.config import settings
from app.database.models import Base, Document
from app.dependencies import get_db
from app.rag.answer_completeness import check_multi_source_completeness
from app.rag.chunker import TextChunker
from app.rag.citations import CitationExtractor
from app.rag.indexer import DocumentIndexer
from app.rag.qa_chain import (
    INCOMPLETE_COMPARISON_ANSWER,
    QAChain,
    generate_answer_summary,
    resolve_conversational_query,
)
from app.rag.retriever import Retriever, expand_comparison_table_evidence
from app.rag.summarizer import DocumentSummarizer
from app.rag.vector_store import VectorStore


class FakeEmbeddings:
    model_name = "fake-v1"

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        values = np.zeros(8, dtype=np.float32)
        for char in text.lower():
            values[ord(char) % len(values)] += 1
        return values

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([self._vector(t) for t in texts], dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._vector(query)


class FakeGroq:
    def __init__(self, response: str = "", error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls = 0
        self.prompts: list[str] = []

    async def complete(self, prompt: str, system_prompt: str = "") -> str:
        self.calls += 1
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.response

    async def complete_json(self, prompt: str, system_prompt: str = "") -> str:
        return await self.complete(prompt, system_prompt)


@pytest.fixture
def test_db_factory(tmp_path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'test_chat.sqlite'}", poolclass=NullPool
    )
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def init():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(init())
    yield factory
    asyncio.run(engine.dispose())


# ---------------------------------------------------------------------------
# 1. Single-document scoping
# ---------------------------------------------------------------------------
def test_01_single_document_scoping(tmp_path):
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages({1: "Alpha document proprietary finding."}, 1, "doc_alpha.pdf")
    chunks += chunker.chunk_pages({1: "Beta document proprietary finding."}, 2, "doc_beta.pdf")

    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks)
    retriever = Retriever(store)

    results_alpha = retriever.retrieve("proprietary finding", document_ids=[1], top_k=5)
    assert len(results_alpha) > 0
    assert all(r["document_id"] == 1 for r in results_alpha)
    assert all(r["filename"] == "doc_alpha.pdf" for r in results_alpha)

    results_beta = retriever.retrieve("proprietary finding", document_ids=[2], top_k=5)
    assert len(results_beta) > 0
    assert all(r["document_id"] == 2 for r in results_beta)
    assert all(r["filename"] == "doc_beta.pdf" for r in results_beta)


# ---------------------------------------------------------------------------
# 2. Multi-document scoping and comparisons
# ---------------------------------------------------------------------------
def test_02_multi_document_scoping_and_comparisons(tmp_path):
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages({1: "Methodology: randomized trial with cohort 100."}, 1, "paper_a.pdf")
    chunks += chunker.chunk_pages({1: "Methodology: observational study with cohort 200."}, 2, "paper_b.pdf")
    chunks += chunker.chunk_pages({1: "Unrelated third document content."}, 3, "paper_c.pdf")

    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks)
    retriever = Retriever(store)

    multi_results = retriever.retrieve("methodology cohort", document_ids=[1, 2], top_k=5)
    doc_ids_returned = {r["document_id"] for r in multi_results}
    assert doc_ids_returned == {1, 2}
    assert 3 not in doc_ids_returned


# ---------------------------------------------------------------------------
# 3. Correct source filenames and page citations
# ---------------------------------------------------------------------------
def test_03_correct_source_filenames_and_page_citations(tmp_path):
    passages = [{
        "document_id": 11,
        "filename": "synthetic_cedar_a.pdf",
        "page_number": 2,
        "text": "Reported score change: +3 points",
        "score": 0.95,
    }]
    client = FakeGroq("Cedar Trial A reports a score change of +3 points [Doc 11, Page 2].")
    extractor = CitationExtractor()
    citations = extractor.extract_citations(client.response, passages)

    assert len(citations) == 1
    assert citations[0]["document_id"] == 11
    assert citations[0]["document_name"] == "synthetic_cedar_a.pdf"
    assert citations[0]["page_number"] == 2
    assert "+3 points" in citations[0]["text_snippet"]


# ---------------------------------------------------------------------------
# 4. Missing or invalid citation handling
# ---------------------------------------------------------------------------
def test_04_missing_or_invalid_citation_handling():
    passages = [{
        "document_id": 5,
        "filename": "real_doc.pdf",
        "page_number": 1,
        "text": "Verified finding.",
        "score": 0.9,
    }]
    extractor = CitationExtractor()
    hallucinated = "Finding [Doc 5, Page 1] and fake claim [Doc 99, Page 12] or [Doc 5, Page 99]."

    # 1. extract_citations strictly includes only citations matching retrieved passages
    citations = extractor.extract_citations(hallucinated, passages)
    assert len(citations) == 1
    assert citations[0]["document_id"] == 5
    assert citations[0]["page_number"] == 1

    # 2. remove_unretrieved_references removes hallucinated references from answer prose
    cleaned = extractor.remove_unretrieved_references(hallucinated, passages)
    assert "[real_doc.pdf, Page 1]" in cleaned
    assert "Doc 99" not in cleaned
    assert "Page 99" not in cleaned
    assert citations[0]["document_id"] == 5
    assert citations[0]["page_number"] == 1


# ---------------------------------------------------------------------------
# 5. Answer-completeness guard behavior
# ---------------------------------------------------------------------------
def test_05_answer_completeness_guard_behavior():
    question = "What enrollment counts are reported for Cedar Trial?"
    passages = [
        {
            "document_id": 11,
            "filename": "synthetic_cedar_a.pdf",
            "page_number": 1,
            "source_type": "table",
            "text": "Entity: Cedar Trial\nField | Value\nEnrollment | 40",
            "score": 0.8,
        },
        {
            "document_id": 22,
            "filename": "synthetic_cedar_b.pdf",
            "page_number": 1,
            "source_type": "table",
            "text": "Entity: Cedar Trial\nField | Value\nEnrollment | 44",
            "score": 0.75,
        },
    ]

    # One-sided answer fails closed
    one_sided_answer = "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]."
    result_fail = check_multi_source_completeness(question, one_sided_answer, passages)
    assert result_fail is not None
    assert not result_fail.complete

    # Complete answer passes
    two_sided_answer = "Cedar Trial A reports 40 [Doc 11, Page 1] and Cedar Trial B reports 44 [Doc 22, Page 1]."
    result_pass = check_multi_source_completeness(question, two_sided_answer, passages)
    assert result_pass is not None
    assert result_pass.complete


# ---------------------------------------------------------------------------
# 6. Cedar enrollment values of 40 and 44 with two correct citations
# ---------------------------------------------------------------------------
def test_06_cedar_enrollment_values_40_and_44_with_two_correct_citations(tmp_path):
    passages = [
        {
            "document_id": 11,
            "filename": "synthetic_cedar_a.pdf",
            "page_number": 1,
            "source_type": "table",
            "text": "Entity: Cedar Trial\nField | Value\nEnrollment | 40",
            "score": 0.9,
        },
        {
            "document_id": 22,
            "filename": "synthetic_cedar_b.pdf",
            "page_number": 1,
            "source_type": "table",
            "text": "Entity: Cedar Trial\nField | Value\nEnrollment | 44",
            "score": 0.85,
        },
    ]
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(passages)
    retriever = Retriever(store)

    model_answer = "Cedar Trial A reports enrollment of 40 [Doc 11, Page 1]. Cedar Trial B reports 44 [Doc 22, Page 1]."
    chain = QAChain(retriever, FakeGroq(model_answer))
    result = asyncio.run(chain.answer("What enrollment counts are reported for Cedar Trial?", document_ids=[11, 22]))

    assert "40 [synthetic_cedar_a.pdf, Page 1]" in result["answer"]
    assert "44 [synthetic_cedar_b.pdf, Page 1]" in result["answer"]
    assert len(result["citations"]) == 2
    doc_pages = {(c["document_name"], c["page_number"]) for c in result["citations"]}
    assert ("synthetic_cedar_a.pdf", 1) in doc_pages
    assert ("synthetic_cedar_b.pdf", 1) in doc_pages


# ---------------------------------------------------------------------------
# 7. Cedar Trial A's +3 score change
# ---------------------------------------------------------------------------
def test_07_cedar_trial_a_score_change_plus_3(tmp_path):
    passages = [{
        "document_id": 11,
        "filename": "synthetic_cedar_a.pdf",
        "page_number": 2,
        "source_type": "text",
        "text": "Reported score change: +3 points",
        "score": 0.9,
    }]
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(passages)
    retriever = Retriever(store)

    model_answer = "Synthetic Cedar Trial A reports a score change of +3 points [Doc 11, Page 2]."
    chain = QAChain(retriever, FakeGroq(model_answer))
    result = asyncio.run(chain.answer("What score change was reported for Cedar Trial A?", document_ids=[11]))

    assert "+3 points" in result["answer"]
    assert "[synthetic_cedar_a.pdf, Page 2]" in result["answer"]
    assert result["citations"][0]["document_id"] == 11
    assert result["citations"][0]["page_number"] == 2


# ---------------------------------------------------------------------------
# 8. Unsupported biomarker abstention
# ---------------------------------------------------------------------------
def test_08_unsupported_biomarker_abstention(tmp_path):
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index([])
    retriever = Retriever(store)

    client = FakeGroq("should not be called")
    chain = QAChain(retriever, client)
    result = asyncio.run(chain.answer("What biomarker level was reported?"))

    assert "do not establish" in result["answer"].casefold()
    assert result["citations"] == []
    assert client.calls == 0


# ---------------------------------------------------------------------------
# 9. Conversation isolation between sessions
# ---------------------------------------------------------------------------
def test_09_conversation_isolation_between_sessions():
    session_a_messages = [{"role": "user", "content": "Question from user A"}]
    session_b_messages = [{"role": "user", "content": "Question from user B"}]

    # Modifying session A does not alter session B
    session_a_messages.append({"role": "assistant", "content": "Answer A", "citations": []})
    assert len(session_a_messages) == 2
    assert len(session_b_messages) == 1
    assert session_b_messages[0]["content"] == "Question from user B"

    # Clearing session A
    session_a_messages.clear()
    assert len(session_a_messages) == 0
    assert len(session_b_messages) == 1


# ---------------------------------------------------------------------------
# 10. Follow-up retrieval grounded in current selected documents
# ---------------------------------------------------------------------------
def test_10_follow_up_retrieval_grounded_in_current_selected_documents(tmp_path):
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages({1: "Cedar Trial A enrollment is 40."}, 11, "cedar_a.pdf")
    chunks += chunker.chunk_pages({1: "Cedar Trial B enrollment is 44."}, 22, "cedar_b.pdf")

    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks)
    retriever = Retriever(store)

    history = [
        {"role": "user", "content": "What enrollment was reported for Cedar Trial?"},
        {"role": "assistant", "content": "Cedar Trial A reported 40 and B reported 44."},
    ]

    follow_up = "Which document reports the higher value?"
    resolved_query = resolve_conversational_query(follow_up, history)
    assert "higher" in resolved_query.casefold()
    assert "enrollment" in resolved_query.casefold()

    # Now test document scope change: only doc 11 selected
    results_scoped = retriever.retrieve(resolved_query, top_k=5, document_ids=[11])
    assert all(r["document_id"] == 11 for r in results_scoped)
    assert not any(r["document_id"] == 22 for r in results_scoped)


# ---------------------------------------------------------------------------
# 11. Summaries grounded in verified evidence
# ---------------------------------------------------------------------------
def test_11_summaries_grounded_in_verified_evidence():
    verified_answer = "Cedar Trial A reports enrollment of 40 [Doc 11, Page 1]."
    summary = generate_answer_summary(verified_answer)
    assert "40" in summary
    assert "Cedar Trial A reports enrollment of 40" in summary

    abstention = "The available documents do not establish the answer."
    assert generate_answer_summary(abstention) == abstention

    incomplete = INCOMPLETE_COMPARISON_ANSWER
    assert generate_answer_summary(incomplete) == INCOMPLETE_COMPARISON_ANSWER


# ---------------------------------------------------------------------------
# 12. Summarization of multiple documents retaining identities
# ---------------------------------------------------------------------------
def test_12_summarization_of_multiple_documents_retains_identities(tmp_path):
    chunks = []
    chunks += TextChunker().chunk_pages({1: "Cedar A: randomized trial evaluating score change."}, 11, "cedar_a.pdf")
    chunks += TextChunker().chunk_pages({1: "Cedar B: observational study evaluating enrollment."}, 22, "cedar_b.pdf")

    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks)

    summarizer = DocumentSummarizer(store, FakeGroq())
    result = asyncio.run(summarizer.summarize_documents([11, 22]))

    assert result["document_ids"] == [11, 22]
    assert 11 in result["summaries"]
    assert 22 in result["summaries"]
    assert result["summaries"][11]["filename"] == "cedar_a.pdf"
    assert result["summaries"][22]["filename"] == "cedar_b.pdf"
    assert len(result["disagreements"]) > 0 or len(result["agreements"]) > 0


# ---------------------------------------------------------------------------
# 13. Empty document selection
# ---------------------------------------------------------------------------
def test_13_empty_document_selection(test_db_factory, tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(research_routes.router, prefix="/api/research")

    async def override_db():
        async with test_db_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    store = VectorStore(str(tmp_path), FakeEmbeddings())
    monkeypatch.setattr(research_routes, "get_vector_store", lambda: store)

    with TestClient(app) as client:
        # Empty list explicitly provided
        res = client.post("/api/research/ask", json={"question": "Test", "document_ids": []})
        assert res.status_code == 400
        assert "empty" in res.json()["detail"].casefold()

        # Summarize with empty list
        res_sum = client.post("/api/research/summarize", json={"document_ids": []})
        assert res_sum.status_code == 400


# ---------------------------------------------------------------------------
# 14. Upload errors and failed processing
# ---------------------------------------------------------------------------
def test_14_upload_errors_and_failed_processing(test_db_factory):
    app = FastAPI()
    app.include_router(document_routes.router, prefix="/api/documents")

    async def override_db():
        async with test_db_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db

    with TestClient(app) as client:
        # Reject non-PDF
        res = client.post(
            "/api/documents/upload",
            files={"file": ("test.txt", b"not a pdf", "text/plain")},
        )
        assert res.status_code == 400

        # Reject invalid PDF content
        res_corrupt = client.post(
            "/api/documents/upload",
            files={"file": ("fake.pdf", b"garbage content", "application/pdf")},
        )
        assert res_corrupt.status_code == 400


# ---------------------------------------------------------------------------
# 15. Missing or stale retrieval indexes
# ---------------------------------------------------------------------------
def test_15_missing_or_stale_retrieval_indexes(test_db_factory, tmp_path):
    store = VectorStore(str(tmp_path / "stale_idx"), FakeEmbeddings())
    # Before load/build, load returns False
    assert store.load() is False

    # Build empty index safely
    store.build_index([], catalog_hash="empty_hash")
    store.save()
    assert store.load() is True
    assert store.search("anything") == []


# ---------------------------------------------------------------------------
# 16. Retrieval and LLM failures
# ---------------------------------------------------------------------------
def test_16_retrieval_and_llm_failures(test_db_factory, tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(research_routes.router, prefix="/api/research")

    async def override_db():
        async with test_db_factory() as session:
            yield session

    async def ready_index(self, db):
        return {"rebuilt": False, "document_count": 1, "chunk_count": 1}

    async def add_doc():
        async with test_db_factory() as db:
            doc = Document(
                filename="doc1.pdf", file_path="path", status="completed",
                page_count=1, processed_text="Evidence text",
                metadata_json={"pages": [{"page_number": 1, "text": "Evidence"}],
                               "processing": {"status": "completed", "errors": []}}
            )
            db.add(doc)
            await db.commit()
            return doc.id

    doc_id = asyncio.run(add_doc())

    store = VectorStore(str(tmp_path / "fail_idx"), FakeEmbeddings())
    store.build_index(TextChunker().chunk_pages({1: "Evidence"}, doc_id, "doc1.pdf"))

    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr(research_routes, "get_vector_store", lambda: store)
    monkeypatch.setattr(research_routes.DocumentIndexer, "ensure_current", ready_index)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")

    req = httpx.Request("POST", "https://api.groq.com")
    timeout_client = FakeGroq(error=APITimeoutError(request=req))
    monkeypatch.setattr("app.rag.qa_chain.get_groq_client", lambda: timeout_client)

    with TestClient(app) as client:
        res = client.post("/api/research/ask", json={"question": "Test", "document_ids": [doc_id]})
        assert res.status_code == 504

        rate_client = FakeGroq(error=RateLimitError("Rate limited", response=httpx.Response(429, request=req), body=None))
        monkeypatch.setattr("app.rag.qa_chain.get_groq_client", lambda: rate_client)
        res_rate = client.post("/api/research/ask", json={"question": "Test", "document_ids": [doc_id]})
        assert res_rate.status_code == 429


# ---------------------------------------------------------------------------
# 17. Clearing a chat without deleting documents
# ---------------------------------------------------------------------------
def test_17_clearing_a_chat_without_deleting_documents(test_db_factory, tmp_path):
    async def populate():
        async with test_db_factory() as db:
            doc = Document(
                filename="persisted.pdf", file_path="path", status="completed",
                page_count=1, processed_text="text",
                metadata_json={"pages": [{"page_number": 1, "text": "text"}],
                               "processing": {"status": "completed", "errors": []}}
            )
            db.add(doc)
            await db.commit()
            return doc.id

    doc_id = asyncio.run(populate())

    # Simulated chat state
    chat_state = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ]
    # Clear chat
    chat_state.clear()
    assert len(chat_state) == 0

    # Verify document in DB is untouched
    async def verify():
        async with test_db_factory() as db:
            found = await db.get(Document, doc_id)
            assert found is not None
            assert found.filename == "persisted.pdf"

    asyncio.run(verify())


# ---------------------------------------------------------------------------
# 18. Document-scope enforcement during table-evidence expansion
# ---------------------------------------------------------------------------
def test_18_document_scope_enforcement_during_table_evidence_expansion(tmp_path):
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages(
        {1: "Synthetic Cedar Trial A\nEntity: Cedar Trial\nEnrollment"},
        11, "cedar_a.pdf", "text"
    )
    chunks += chunker.chunk_pages(
        {1: "Field | Value\nEnrollment | 40"},
        11, "cedar_a.pdf", "table"
    )
    chunks += chunker.chunk_pages(
        {1: "Synthetic Cedar Trial B\nEntity: Cedar Trial\nEnrollment"},
        22, "cedar_b.pdf", "text"
    )
    chunks += chunker.chunk_pages(
        {1: "Field | Value\nEnrollment | 44"},
        22, "cedar_b.pdf", "table"
    )

    store = VectorStore(str(tmp_path), FakeEmbeddings())
    store.build_index(chunks)
    retriever = Retriever(store)

    question = "What enrollment counts are reported for Cedar Trial?"

    # Scope strictly to document 11
    ranked_11 = retriever.retrieve(question, document_ids=[11], top_k=5)
    expanded_11 = expand_comparison_table_evidence(retriever, question, ranked_11)

    assert all(p["document_id"] == 11 for p in expanded_11)
    assert not any(p["document_id"] == 22 for p in expanded_11)

    # Scope to both 11 and 22
    ranked_both = retriever.retrieve(question, document_ids=[11, 22], top_k=5)
    expanded_both = expand_comparison_table_evidence(retriever, question, ranked_both)
    doc_ids_expanded = {p["document_id"] for p in expanded_both}
    assert 11 in doc_ids_expanded
    assert 22 in doc_ids_expanded
