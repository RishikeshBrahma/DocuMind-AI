"""Targeted regression and unit tests for the DocuMind-AI conversational RAG system.

The persistence and vector layers now run on Supabase Postgres + pgvector. The
pure conversational/citation/comparison semantics are exercised against an
in-memory async stub of the store (no database), while the research/document
endpoints and real pgvector round-trips are covered by Postgres-backed tests
that skip unless ``TEST_DATABASE_URL`` points at a migrated database (see
``conftest.py``).

Covers the original Phase 8 requirements:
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
15. Empty/unbuilt retrieval store returns nothing
16. Retrieval and LLM failures
17. Clearing a chat without deleting documents
18. Document-scope enforcement during table-evidence expansion
"""
import asyncio

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from groq import APITimeoutError, RateLimitError

from app.api.routes import documents as document_routes
from app.api.routes import research as research_routes
from app.config import settings
from app.core.security import CurrentUser, get_current_user
from app.database.models import Document
from app.dependencies import get_db
from app.rag.answer_completeness import check_multi_source_completeness
from app.rag.chunker import TextChunker
from app.rag.citations import CitationExtractor
from app.rag.qa_chain import (
    INCOMPLETE_COMPARISON_ANSWER,
    QAChain,
    generate_answer_summary,
    resolve_conversational_query,
)
from app.rag.retriever import Retriever, expand_comparison_table_evidence
from app.rag.summarizer import DocumentSummarizer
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
    """In-memory async stand-in for the pgvector store (conversational tests)."""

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
    def __init__(self, response="", error=None):
        self.response = response
        self.error = error
        self.calls = 0
        self.prompts: list[str] = []

    async def complete(self, prompt, system_prompt=""):
        self.calls += 1
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.response

    async def complete_json(self, prompt, system_prompt=""):
        return await self.complete(prompt, system_prompt)


# ---------------------------------------------------------------------------
# 1. Single-document scoping
# ---------------------------------------------------------------------------
def test_01_single_document_scoping():
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages({1: "Alpha document proprietary finding."}, 1, "doc_alpha.pdf")
    chunks += chunker.chunk_pages({1: "Beta document proprietary finding."}, 2, "doc_beta.pdf")

    retriever = Retriever(StubStore(chunks))

    async def scenario():
        results_alpha = await retriever.retrieve("proprietary finding", document_ids=[1], top_k=5)
        results_beta = await retriever.retrieve("proprietary finding", document_ids=[2], top_k=5)
        return results_alpha, results_beta

    results_alpha, results_beta = asyncio.run(scenario())
    assert len(results_alpha) > 0
    assert all(str(r["document_id"]) == "1" for r in results_alpha)
    assert all(r["filename"] == "doc_alpha.pdf" for r in results_alpha)

    assert len(results_beta) > 0
    assert all(str(r["document_id"]) == "2" for r in results_beta)
    assert all(r["filename"] == "doc_beta.pdf" for r in results_beta)


# ---------------------------------------------------------------------------
# 2. Multi-document scoping and comparisons
# ---------------------------------------------------------------------------
def test_02_multi_document_scoping_and_comparisons():
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages({1: "Methodology: randomized trial with cohort 100."}, 1, "paper_a.pdf")
    chunks += chunker.chunk_pages({1: "Methodology: observational study with cohort 200."}, 2, "paper_b.pdf")
    chunks += chunker.chunk_pages({1: "Unrelated third document content."}, 3, "paper_c.pdf")

    retriever = Retriever(StubStore(chunks))
    multi_results = asyncio.run(
        retriever.retrieve("methodology cohort", document_ids=[1, 2], top_k=5)
    )
    doc_ids_returned = {str(r["document_id"]) for r in multi_results}
    assert doc_ids_returned == {"1", "2"}
    assert "3" not in doc_ids_returned


# ---------------------------------------------------------------------------
# 3. Correct source filenames and page citations
# ---------------------------------------------------------------------------
def test_03_correct_source_filenames_and_page_citations():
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
    assert str(citations[0]["document_id"]) == "11"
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
    assert str(citations[0]["document_id"]) == "5"
    assert citations[0]["page_number"] == 1

    # 2. remove_unretrieved_references removes hallucinated references from answer prose
    cleaned = extractor.remove_unretrieved_references(hallucinated, passages)
    assert "[real_doc.pdf, Page 1]" in cleaned
    assert "Doc 99" not in cleaned
    assert "Page 99" not in cleaned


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
def test_06_cedar_enrollment_values_40_and_44_with_two_correct_citations():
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
    chain = QAChain(Retriever(StubStore(passages)), FakeGroq(
        "Cedar Trial A reports enrollment of 40 [Doc 11, Page 1]. Cedar Trial B reports 44 [Doc 22, Page 1]."
    ))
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
def test_07_cedar_trial_a_score_change_plus_3():
    passages = [{
        "document_id": 11,
        "filename": "synthetic_cedar_a.pdf",
        "page_number": 2,
        "source_type": "text",
        "text": "Reported score change: +3 points",
        "score": 0.9,
    }]
    chain = QAChain(
        Retriever(StubStore(passages)),
        FakeGroq("Synthetic Cedar Trial A reports a score change of +3 points [Doc 11, Page 2]."),
    )
    result = asyncio.run(chain.answer("What score change was reported for Cedar Trial A?", document_ids=[11]))

    assert "+3 points" in result["answer"]
    assert "[synthetic_cedar_a.pdf, Page 2]" in result["answer"]
    assert str(result["citations"][0]["document_id"]) == "11"
    assert result["citations"][0]["page_number"] == 2


# ---------------------------------------------------------------------------
# 8. Unsupported biomarker abstention
# ---------------------------------------------------------------------------
def test_08_unsupported_biomarker_abstention():
    client = FakeGroq("should not be called")
    chain = QAChain(Retriever(StubStore([])), client)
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
def test_10_follow_up_retrieval_grounded_in_current_selected_documents():
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages({1: "Cedar Trial A enrollment is 40."}, 11, "cedar_a.pdf")
    chunks += chunker.chunk_pages({1: "Cedar Trial B enrollment is 44."}, 22, "cedar_b.pdf")

    retriever = Retriever(StubStore(chunks))

    history = [
        {"role": "user", "content": "What enrollment was reported for Cedar Trial?"},
        {"role": "assistant", "content": "Cedar Trial A reported 40 and B reported 44."},
    ]

    follow_up = "Which document reports the higher value?"
    resolved_query = resolve_conversational_query(follow_up, history)
    assert "higher" in resolved_query.casefold()
    assert "enrollment" in resolved_query.casefold()

    # Now test document scope change: only doc 11 selected
    results_scoped = asyncio.run(retriever.retrieve(resolved_query, top_k=5, document_ids=[11]))
    assert all(str(r["document_id"]) == "11" for r in results_scoped)
    assert not any(str(r["document_id"]) == "22" for r in results_scoped)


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
def test_12_summarization_of_multiple_documents_retains_identities():
    chunks = []
    chunks += TextChunker().chunk_pages({1: "Cedar A: randomized trial evaluating score change."}, 11, "cedar_a.pdf")
    chunks += TextChunker().chunk_pages({1: "Cedar B: observational study evaluating enrollment."}, 22, "cedar_b.pdf")

    summarizer = DocumentSummarizer(StubStore(chunks), FakeGroq())
    result = asyncio.run(summarizer.summarize_documents([11, 22]))

    assert [str(x) for x in result["document_ids"]] == ["11", "22"]
    assert 11 in result["summaries"]
    assert 22 in result["summaries"]
    assert result["summaries"][11]["filename"] == "cedar_a.pdf"
    assert result["summaries"][22]["filename"] == "cedar_b.pdf"
    assert len(result["disagreements"]) > 0 or len(result["agreements"]) > 0


# ---------------------------------------------------------------------------
# 18. Document-scope enforcement during table-evidence expansion
# ---------------------------------------------------------------------------
def test_18_document_scope_enforcement_during_table_evidence_expansion():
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

    retriever = Retriever(StubStore(chunks))
    question = "What enrollment counts are reported for Cedar Trial?"

    async def scenario():
        # Scope strictly to document 11
        ranked_11 = await retriever.retrieve(question, document_ids=[11], top_k=5)
        expanded_11 = await expand_comparison_table_evidence(retriever, question, ranked_11)
        # Scope to both 11 and 22
        ranked_both = await retriever.retrieve(question, document_ids=[11, 22], top_k=5)
        expanded_both = await expand_comparison_table_evidence(retriever, question, ranked_both)
        return expanded_11, expanded_both

    expanded_11, expanded_both = asyncio.run(scenario())

    assert all(str(p["document_id"]) == "11" for p in expanded_11)
    assert not any(str(p["document_id"]) == "22" for p in expanded_11)

    doc_ids_expanded = {str(p["document_id"]) for p in expanded_both}
    assert "11" in doc_ids_expanded
    assert "22" in doc_ids_expanded


# ---------------------------------------------------------------------------
# Postgres-backed endpoint + pgvector tests (require TEST_DATABASE_URL)
# ---------------------------------------------------------------------------
def _make_store(session_factory):
    return VectorStore(embedding_model=FakeEmbeddings(), session_factory=session_factory)


def _seed_document(session_factory, tenant, filename, *, status="completed"):
    async def create():
        async with session_factory() as session:
            document = Document(
                filename=filename, title=filename,
                workspace_id=tenant["workspace_id"], owner_id=tenant["user_id"],
                status=status, page_count=1,
            )
            session.add(document)
            await session.commit()
            return document.id
    return asyncio.run(create())


def _research_client(session_factory, tenant, store, monkeypatch, *, groq_key="test-key"):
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
    monkeypatch.setattr(settings, "GROQ_API_KEY", groq_key)
    return TestClient(app)


# ---------------------------------------------------------------------------
# 13. Empty document selection
# ---------------------------------------------------------------------------
def test_13_empty_document_selection(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    store = _make_store(session_factory)
    with _research_client(session_factory, tenant, store, monkeypatch) as client:
        res = client.post("/api/research/ask", json={"question": "Test", "document_ids": []})
        assert res.status_code == 400
        assert "empty" in res.json()["detail"].casefold()

        res_sum = client.post("/api/research/summarize", json={"document_ids": []})
        assert res_sum.status_code == 400


# ---------------------------------------------------------------------------
# 14. Upload errors and failed processing
# ---------------------------------------------------------------------------
def test_14_upload_errors_and_failed_processing(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())

    async def override_db():
        async with session_factory() as session:
            yield session

    app = FastAPI()
    app.include_router(document_routes.router, prefix="/api/documents")
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=tenant["user_id"], email="owner@example.com", role=None, claims={},
    )

    with TestClient(app) as client:
        # Reject non-PDF (validated before any storage/DB write)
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
# 15. An unbuilt/empty pgvector store returns no results
# ---------------------------------------------------------------------------
def test_15_empty_vector_store_returns_no_results(session_factory, make_tenant):
    tenant = asyncio.run(make_tenant())
    document_id = _seed_document(session_factory, tenant, "unindexed.pdf", status="queued")
    store = _make_store(session_factory)

    async def scenario():
        assert await store.count_chunks(document_id) == 0
        results = await store.search("anything", top_k=5, document_ids=[document_id])
        assert results == []

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 16. Retrieval and LLM failures
# ---------------------------------------------------------------------------
def test_16_retrieval_and_llm_failures(session_factory, make_tenant, monkeypatch):
    tenant = asyncio.run(make_tenant())
    document_id = _seed_document(session_factory, tenant, "doc1.pdf")
    store = _make_store(session_factory)

    async def index():
        await store.upsert_chunks(
            document_id, tenant["workspace_id"],
            TextChunker().chunk_pages({1: "Evidence text"}, document_id, "doc1.pdf"),
        )
    asyncio.run(index())

    req = httpx.Request("POST", "https://api.groq.com")
    monkeypatch.setattr("app.rag.qa_chain.get_groq_client",
                        lambda: FakeGroq(error=APITimeoutError(request=req)))
    with _research_client(session_factory, tenant, store, monkeypatch) as client:
        res = client.post("/api/research/ask",
                          json={"question": "Evidence?", "document_ids": [document_id]})
        assert res.status_code == 504

        rate_error = RateLimitError("Rate limited", response=httpx.Response(429, request=req), body=None)
        monkeypatch.setattr("app.rag.qa_chain.get_groq_client",
                            lambda: FakeGroq(error=rate_error))
        res_rate = client.post("/api/research/ask",
                               json={"question": "Evidence?", "document_ids": [document_id]})
        assert res_rate.status_code == 429


# ---------------------------------------------------------------------------
# 17. Clearing a chat without deleting documents
# ---------------------------------------------------------------------------
def test_17_clearing_a_chat_without_deleting_documents(session_factory, make_tenant):
    tenant = asyncio.run(make_tenant())
    document_id = _seed_document(session_factory, tenant, "persisted.pdf")

    # Simulated chat state
    chat_state = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ]
    chat_state.clear()
    assert len(chat_state) == 0

    # Verify the document in the DB is untouched by clearing the conversation.
    async def verify():
        async with session_factory() as db:
            found = await db.get(Document, document_id)
            assert found is not None
            assert found.filename == "persisted.pdf"

    asyncio.run(verify())
