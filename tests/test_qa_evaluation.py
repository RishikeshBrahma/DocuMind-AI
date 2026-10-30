"""Offline regression coverage for QA answer/citation evaluation."""
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import httpx
from groq import BadRequestError

import app.ai.groq_client as groq_client_module
from app.rag.qa_chain import QAChain, INCOMPLETE_COMPARISON_ANSWER
from app.rag.answer_completeness import check_multi_source_completeness
from app.rag.chunker import TextChunker
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.ai.prompts import QA_PROMPT, QA_SYSTEM_PROMPT
from evaluation.generate_qa_predictions import (
    RecordingRetriever,
    _prepare_qa_environment,
    collect_qa_predictions,
    make_prediction_document,
)
from evaluation.generate_retrieval_predictions import (
    RetrievalEvaluationError,
    _validate_isolated_configuration,
)
from evaluation.run_evaluation import evaluate, load_json


ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH = load_json(ROOT / "evaluation" / "ground_truth.json")
PARAPHRASE_GROUND_TRUTH = load_json(ROOT / "evaluation" / "ground_truth.rag-paraphrases.json")


class StubRetriever:
    def __init__(self, passages):
        self.passages = passages

    async def retrieve(self, query, top_k=5, document_ids=None, min_score=0.0,
                       workspace_ids=None):
        return self.passages[:top_k]

    @staticmethod
    def format_context(passages):
        return "retrieved test evidence"


class StubGroq:
    def __init__(self, response):
        self.response = response
        self.calls = 0
        self.prompts = []

    async def complete(self, prompt, system_prompt=""):
        self.calls += 1
        self.prompts.append((prompt, system_prompt))
        return self.response


def test_benchmark_unsupported_question_returns_insufficient_evidence_without_generation():
    qa = next(item for item in GROUND_TRUTH["qa_pairs"] if item["id"] == "unsupported-biomarker-question")
    model = StubGroq("should not be requested")
    result = asyncio.run(QAChain(StubRetriever([]), model).answer(qa["question"]))

    assert "do not establish" in result["answer"].casefold()
    assert result["citations"] == []
    assert model.calls == 0


def test_paraphrased_absent_evidence_question_still_abstains_without_generation():
    qa = next(
        item for item in PARAPHRASE_GROUND_TRUTH["qa_pairs"]
        if item["id"] == "maple-unsupported-biomarker"
    )
    model = StubGroq("should not be requested")
    result = asyncio.run(QAChain(StubRetriever([]), model).answer(qa["question"]))

    assert "do not establish" in result["answer"].casefold()
    assert result["citations"] == []
    assert model.calls == 0


def test_qa_chain_citation_resolves_to_the_actual_retrieved_benchmark_page():
    qa = next(item for item in GROUND_TRUTH["qa_pairs"] if item["id"] == "cedar-a-score-change")
    model = StubGroq("Cedar Trial A reports a score change. [Doc 11, Page 2]")
    retriever = StubRetriever([{
        "document_id": 11,
        "filename": "synthetic_cedar_a.pdf",
        "page_number": 2,
        "text": "Reported score change: +3 points",
        "score": 0.9,
    }])
    result = asyncio.run(QAChain(retriever, model).answer(qa["question"]))

    assert model.calls == 1
    assert "[synthetic_cedar_a.pdf, Page 2]" in result["answer"]
    assert result["citations"][0]["document_name"] == qa["expected_evidence"][0]["document_key"]
    assert result["citations"][0]["page_number"] == qa["expected_evidence"][0]["page_number"]


@pytest.mark.parametrize(("qa_id", "document_id", "passage", "mock_answer"), [
    (
        "cedar-score-paraphrase-points", 11,
        "Reported score change: +3 points",
        "Cedar Trial A reports +3 points [Doc 11, Page 2].",
    ),
    (
        "maple-prose-enrollment-layout", 33,
        "The Maple Trial enrolled 29 participants.",
        "The Maple Trial enrolled 29 participants [Doc 33, Page 1].",
    ),
])
def test_synthetic_paraphrase_qa_preserves_mocked_citation_validation(
    qa_id, document_id, passage, mock_answer,
):
    qa = next(item for item in PARAPHRASE_GROUND_TRUTH["qa_pairs"] if item["id"] == qa_id)
    source_key = qa["expected_evidence"][0]["document_key"]
    expected_page = qa["expected_evidence"][0]["page_number"]
    retriever = StubRetriever([{
        "document_id": document_id,
        "filename": source_key,
        "page_number": expected_page,
        "text": passage,
        "score": 0.9,
    }])
    model = StubGroq(mock_answer)

    result = asyncio.run(QAChain(retriever, model).answer(qa["question"]))

    assert model.calls == 1
    assert result["citations"] == [{
        "document_id": document_id,
        "document_name": source_key,
        "page_number": expected_page,
        "text_snippet": passage,
        "relevance_score": 0.9,
    }]


def test_qa_diagnostics_are_optional_for_interface_only_retrievers(monkeypatch):
    import app.rag.qa_chain as qa_chain_module

    events = []
    monkeypatch.setattr(
        qa_chain_module, "_log_trace",
        lambda trace_id, event, **fields: events.append((event, fields)),
    )
    retriever = StubRetriever([{
        "document_id": 11,
        "filename": "synthetic_cedar_a.pdf",
        "page_number": 2,
        "text": "Reported score change: +3 points",
        "score": 0.9,
    }])
    result = asyncio.run(QAChain(
        retriever,
        StubGroq("Cedar Trial A reports +3 points [Doc 11, Page 2]."),
    ).answer("What score change did Cedar Trial A report?"))

    assert "+3 points [synthetic_cedar_a.pdf, Page 2]" in result["answer"]
    assert result["citations"][0]["document_id"] == 11
    assert result["citations"][0]["page_number"] == 2
    retrieval_event = next(fields for event, fields in events if event == "rag_initial_retrieval")
    assert retrieval_event["index_version"] is None
    assert result["trace_id"]


def test_qa_diagnostics_keep_index_version_when_retriever_exposes_it(monkeypatch):
    import app.rag.qa_chain as qa_chain_module

    events = []
    monkeypatch.setattr(
        qa_chain_module, "_log_trace",
        lambda trace_id, event, **fields: events.append((event, fields)),
    )
    retriever = StubRetriever([{
        "document_id": 11,
        "filename": "synthetic_cedar_a.pdf",
        "page_number": 2,
        "text": "Reported score change: +3 points",
        "score": 0.9,
    }])
    retriever.vector_store = SimpleNamespace()
    asyncio.run(QAChain(
        retriever,
        StubGroq("Cedar Trial A reports +3 points [Doc 11, Page 2]."),
    ).answer("What score change did Cedar Trial A report?"))

    retrieval_event = next(fields for event, fields in events if event == "rag_initial_retrieval")
    assert retrieval_event["index_version"] == "pgvector"


def _cedar_enrollment_passages(*, include_a_table=False):
    passages = [
        {
            "document_id": 11,
            "filename": "synthetic_cedar_a.pdf",
            "page_number": 1,
            "source_type": "text",
            "chunk_id": "cedar-a-text",
            "text": "Synthetic Cedar Trial A\nEntity: Cedar Trial\nStudy ID: SYN-CEDAR-A\nField\nValue\nEnrollment",
            "score": 0.8,
        },
        {
            "document_id": 22,
            "filename": "synthetic_cedar_b.pdf",
            "page_number": 1,
            "source_type": "text",
            "chunk_id": "cedar-b-text",
            "text": "Synthetic Cedar Trial B\nEntity: Cedar Trial\nStudy ID: SYN-CEDAR-B\nField\nValue\nEnrollment",
            "score": 0.75,
        },
        {
            "document_id": 22,
            "filename": "synthetic_cedar_b.pdf",
            "page_number": 1,
            "source_type": "table",
            "chunk_id": "cedar-b-table",
            "text": "Field | Value\nEnrollment | 44",
            "score": 0.7,
        },
    ]
    if include_a_table:
        passages.append({
            "document_id": 11,
            "filename": "synthetic_cedar_a.pdf",
            "page_number": 1,
            "source_type": "table",
            "chunk_id": "cedar-a-table",
            "text": "Field | Value\nEnrollment | 40",
            "score": 0.65,
        })
    return passages


def test_multi_source_guard_rejects_incomplete_enrollment_answer():
    question = "What enrollment counts are reported for Cedar Trial?"
    answer = "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]."
    result = check_multi_source_completeness(question, answer, _cedar_enrollment_passages())

    assert result is not None
    assert [(claim.document_id, claim.value) for claim in result.missing_values] == []
    assert [(claim.document_id, claim.page_number) for claim in result.missing_source_values] == [("11", 1)]
    assert result.missing_citations == ()

    chain = QAChain(StubRetriever(_cedar_enrollment_passages()), StubGroq(answer))
    response = asyncio.run(chain.answer(question, document_ids=[11, 22]))
    assert response["answer"] == INCOMPLETE_COMPARISON_ANSWER
    assert response["citations"] == []


def test_multi_source_guard_rejects_one_sided_answer_when_both_conflicting_values_are_retrieved():
    question = "What enrollment counts are reported for Cedar Trial?"
    answer = "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]."
    passages = _cedar_enrollment_passages(include_a_table=True)
    result = check_multi_source_completeness(question, answer, passages)

    assert result is not None
    assert [(claim.document_id, claim.value) for claim in result.missing_values] == [("11", "40")]
    assert [(claim.document_id, claim.page_number) for claim in result.missing_citations] == [("11", 1)]
    assert result.missing_source_values == ()

    response = asyncio.run(
        QAChain(StubRetriever(passages), StubGroq(answer)).answer(question, document_ids=[11, 22])
    )
    assert response["answer"] == INCOMPLETE_COMPARISON_ANSWER
    assert response["citations"] == []


def test_multi_source_guard_accepts_each_value_with_its_own_page_citation():
    question = "What enrollment counts are reported for Cedar Trial?"
    answer = (
        "Cedar Trial A reports enrollment of 40 [Doc 11, Page 1]. "
        "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]."
    )
    passages = _cedar_enrollment_passages(include_a_table=True)
    result = check_multi_source_completeness(question, answer, passages)
    assert result is not None and result.complete

    chain = QAChain(StubRetriever(passages), StubGroq(answer))
    response = asyncio.run(chain.answer(question, document_ids=[11, 22]))
    assert "40 [synthetic_cedar_a.pdf, Page 1]" in response["answer"]
    assert "44 [synthetic_cedar_b.pdf, Page 1]" in response["answer"]
    assert [(item["document_id"], item["page_number"]) for item in response["citations"]] == [
        (11, 1), (22, 1),
    ]


@pytest.mark.skip(
    reason="Rebuilding the isolated evaluation index on pgvector is a deferred follow-up "
           "(Supabase migration plan, Phase 7): this relies on the removed FAISS "
           "VectorStore(...).metadata/.loaded and DocumentIndexer.chunks_for_documents APIs."
)
def test_qa_expands_only_matching_cedar_table_rows_and_cites_both_sources(tmp_path, monkeypatch):
    question = "What enrollment counts are reported for Cedar Trial?"
    passages = _cedar_enrollment_passages()
    from app.ingestion.table_extractor import TableExtractor
    from app.rag.indexer import DocumentIndexer

    extractor = TableExtractor()
    documents = []
    for document_id, filename in (
        (11, "synthetic_cedar_a.pdf"), (22, "synthetic_cedar_b.pdf")
    ):
        tables = extractor.extract_tables(str(ROOT / "evaluation" / "datasets" / filename))
        page_tables = {1: tables}
        pages = [
            {"page_number": 1, "text": "", "tables": page_tables[1],
             "table_text": extractor.tables_to_markdown(page_tables[1])},
            {"page_number": 2, "text": ""},
        ]
        documents.append(SimpleNamespace(
            id=document_id, filename=filename, status="completed", page_count=2,
            processed_text="", metadata_json={
                "pages": pages, "processing": {"status": "completed", "errors": []},
            },
        ))
    indexed_chunks, _ = DocumentIndexer.chunks_for_documents(documents)

    chunker = TextChunker()
    table_chunks = [chunk for chunk in indexed_chunks if chunk["source_type"] == "table"]
    ranked_b_table = next(
        chunk for chunk in table_chunks
        if chunk["document_id"] == 22 and chunk["page_number"] == 1
    )
    passages[-1] = {**ranked_b_table, "score": 0.7}
    # Same field/numeric content is excluded when it belongs to another entity;
    # another enrollment row from Cedar is excluded when it is on another page.
    table_chunks.extend(chunker.chunk_pages(
        {1: "| Field | Value |\n| Enrollment | 9 |"}, 33, "synthetic_birch.pdf", "table",
    ))
    table_chunks.extend(chunker.chunk_pages(
        {2: "| Field | Value |\n| Enrollment | 99 |"}, 11, "synthetic_cedar_a.pdf", "table",
    ))
    store = VectorStore(str(tmp_path / "table-index"), embedding_model=object())
    store.metadata = table_chunks
    store.loaded = True
    table_lookup = Retriever(store)

    class TableAwareRetriever(StubRetriever):
        def retrieve_table_evidence(self, field, document_ids, source_pages=None):
            return table_lookup.retrieve_table_evidence(field, document_ids, source_pages)

        @staticmethod
        def format_context(expanded_passages):
            return table_lookup.format_context(expanded_passages)

    answer = (
        "Cedar Trial A reports enrollment of 40 [Doc 11, Page 1]. "
        "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]."
    )
    model = StubGroq(answer)
    recorded = RecordingRetriever(TableAwareRetriever(passages))
    chain = QAChain(recorded, model)
    import app.rag.qa_chain as qa_chain_module
    guard_inputs = []
    extract_inputs = []
    strip_inputs = []
    actual_guard = qa_chain_module.check_multi_source_completeness

    def observe_guard(question, answer, evidence):
        guard_inputs.append(evidence)
        return actual_guard(question, answer, evidence)

    monkeypatch.setattr(qa_chain_module, "check_multi_source_completeness", observe_guard)
    actual_extract = chain.citation_extractor.extract_citations
    actual_strip = chain.citation_extractor.remove_unretrieved_references

    def observe_extract(*, answer, passages):
        extract_inputs.append(passages)
        return actual_extract(answer=answer, passages=passages)

    def observe_strip(answer, passages):
        strip_inputs.append(passages)
        return actual_strip(answer, passages)

    monkeypatch.setattr(chain.citation_extractor, "extract_citations", observe_extract)
    monkeypatch.setattr(chain.citation_extractor, "remove_unretrieved_references", observe_strip)
    answers, citations, retrieval, qa_evidence = asyncio.run(collect_qa_predictions(
        {"qa_pairs": [next(
            qa for qa in GROUND_TRUTH["qa_pairs"]
            if qa["id"] == "cedar-enrollment-disagreement"
        )]},
        chain,
        {11: "synthetic_cedar_a.pdf", 22: "synthetic_cedar_b.pdf"},
        top_k=5,
    ))
    response = {
        "answer": answers["cedar-enrollment-disagreement"],
        "citations": citations["cedar-enrollment-disagreement"],
    }

    assert "| Enrollment | 40 |" in model.prompts[0][0]
    assert "| Enrollment | 44 |" in model.prompts[0][0]
    assert "| Age | 18 |" not in model.prompts[0][0]
    assert "| Enrollment | 9 |" not in model.prompts[0][0]
    assert "| Enrollment | 99 |" not in model.prompts[0][0]
    assert "40 [synthetic_cedar_a.pdf, Page 1]" in response["answer"]
    assert "44 [synthetic_cedar_b.pdf, Page 1]" in response["answer"]
    assert response["citations"] == [
        {"document_key": "synthetic_cedar_a.pdf", "page_number": 1},
        {"document_key": "synthetic_cedar_b.pdf", "page_number": 1},
    ]
    assert len(guard_inputs) == len(extract_inputs) == len(strip_inputs) == 1
    assert guard_inputs[0] is recorded.last_context_passages
    assert extract_inputs[0] is recorded.last_context_passages
    assert strip_inputs[0] is recorded.last_context_passages
    source_citations = chain.citation_extractor.extract_citations(
        answer=model.response, passages=recorded.last_context_passages
    )
    assert [(item["document_id"], item["page_number"]) for item in source_citations] == [
        (11, 1), (22, 1),
    ]
    assert "Enrollment | 40" in source_citations[0]["text_snippet"]
    assert "Enrollment | 44" in source_citations[1]["text_snippet"]
    assert "Age | 18" not in source_citations[0]["text_snippet"]
    context_tables = [
        passage for passage in recorded.last_context_passages
        if passage.get("source_type") == "table"
    ]
    assert {(passage["document_id"], passage["page_number"]) for passage in context_tables} == {
        (11, 1), (22, 1),
    }
    completeness = check_multi_source_completeness(
        question, model.response, recorded.last_context_passages
    )
    assert completeness is not None and completeness.complete
    assert {(claim.value, claim.document_id, claim.page_number) for claim in completeness.claims} == {
        ("40", 11, 1), ("44", 22, 1),
    }
    assert retrieval["cedar-enrollment-disagreement"][-1]["source_type"] == "table"
    expanded_rows = qa_evidence["cedar-enrollment-disagreement"]
    assert any(row["document_key"] == "synthetic_cedar_a.pdf"
               and row["page_number"] == 1 and row["source_type"] == "table"
               and "Enrollment | 40" in row["evidence_text"] for row in expanded_rows)
    assert any(row["document_key"] == "synthetic_cedar_b.pdf"
               and row["page_number"] == 1 and row["source_type"] == "table"
               and "Enrollment | 44" in row["evidence_text"] for row in expanded_rows)
    assert all(row.get("chunk_id") and row.get("source_type") in {"text", "table"}
               for row in expanded_rows)
    diagnostic_predictions = make_prediction_document(
        answers, citations, retrieval, qa_evidence, top_k=5
    )
    diagnostic_report = evaluate(GROUND_TRUTH, diagnostic_predictions)
    assert diagnostic_report["metrics"]["retrieval_table_evidence_recall_at_k"]["numerator"] == 1
    assert diagnostic_report["metrics"]["retrieval_table_evidence_recall_at_k"]["denominator"] == 2
    assert diagnostic_report["metrics"]["qa_context_table_evidence_recall"]["numerator"] == 2
    assert diagnostic_report["metrics"]["qa_context_table_evidence_recall"]["denominator"] == 2


@pytest.mark.skip(
    reason="Deferred with the FAISS evaluation-index builder (Supabase migration plan, Phase 7): "
           "uses the removed VectorStore(...).metadata/.loaded table lookup."
)
def test_qa_keeps_safe_fallback_when_a_source_table_row_is_unavailable(tmp_path):
    question = "What enrollment counts are reported for Cedar Trial?"
    only_b_table = TextChunker().chunk_pages(
        {1: "| Field | Value |\n| --- | --- |\n| Enrollment | 44 |"},
        22, "synthetic_cedar_b.pdf", "table",
    )
    store = VectorStore(str(tmp_path / "incomplete-table-index"), embedding_model=object())
    store.metadata = only_b_table
    store.loaded = True
    table_lookup = Retriever(store)

    class TableAwareRetriever(StubRetriever):
        def retrieve_table_evidence(self, field, document_ids, source_pages=None):
            return table_lookup.retrieve_table_evidence(field, document_ids, source_pages)

    one_sided = "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]."
    response = asyncio.run(
        QAChain(RecordingRetriever(TableAwareRetriever(_cedar_enrollment_passages())), StubGroq(one_sided)).answer(
            question, document_ids=[11, 22]
        )
    )
    assert response["answer"] == INCOMPLETE_COMPARISON_ANSWER
    assert response["citations"] == []


@pytest.mark.skip(
    reason="Deferred with the FAISS evaluation-index builder (Supabase migration plan, Phase 7): "
           "uses the removed VectorStore(...).metadata/.loaded table lookup."
)
def test_table_lookup_requires_exact_field_and_requested_source_pages(tmp_path):
    chunker = TextChunker()
    chunks = []
    chunks += chunker.chunk_pages({1: "| Enrollment | 40 |\n| Age | 18 |"}, 11, "cedar-a.pdf", "table")
    chunks += chunker.chunk_pages({1: "| Enrollment | 44 |"}, 22, "cedar-b.pdf", "table")
    chunks += chunker.chunk_pages({1: "| Enrollment | 9 |"}, 33, "birch.pdf", "table")
    chunks += chunker.chunk_pages({2: "| Enrollment | 99 |"}, 11, "cedar-a.pdf", "table")
    store = VectorStore(str(tmp_path / "lookup-index"), embedding_model=object())
    store.metadata = chunks
    store.loaded = True

    found = Retriever(store).retrieve_table_evidence(
        "Enrollment", [11, 22], source_pages=((11, 1), (22, 1))
    )
    assert [(item["document_id"], item["page_number"]) for item in found] == [(11, 1), (22, 1)]
    assert [item["source_type"] for item in found] == ["table", "table"]
    assert [item["filename"] for item in found] == ["cedar-a.pdf", "cedar-b.pdf"]
    assert all(item["chunk_id"] for item in found)
    assert all("Enrollment |" in item["text"] for item in found)
    assert all("Age |" not in item["text"] for item in found)


def test_multi_source_guard_reports_missing_attribution_separately_from_value_coverage():
    question = "What enrollment counts are reported for Cedar Trial?"
    answer = (
        "Cedar Trial A reports enrollment of 40 [Doc 22, Page 1]. "
        "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]."
    )
    passages = _cedar_enrollment_passages(include_a_table=True)
    result = check_multi_source_completeness(question, answer, passages)

    assert result is not None
    assert result.missing_values == ()
    assert [(claim.document_id, claim.page_number) for claim in result.missing_citations] == [("11", 1)]

    response = asyncio.run(
        QAChain(StubRetriever(passages), StubGroq(answer)).answer(
            question, document_ids=[11, 22]
        )
    )
    assert response["answer"] == INCOMPLETE_COMPARISON_ANSWER
    assert response["citations"] == []


def test_multi_source_guard_detects_a_missing_citation_when_all_values_are_present():
    question = "What enrollment counts are reported for Cedar Trial?"
    answer = (
        "Cedar Trial A reports enrollment of 40 [Doc 11, Page 1]. "
        "Cedar Trial B reports enrollment of 44."
    )
    result = check_multi_source_completeness(
        question, answer, _cedar_enrollment_passages(include_a_table=True)
    )

    assert result is not None
    assert result.missing_values == ()
    assert result.missing_source_values == ()
    assert [(claim.document_id, claim.page_number) for claim in result.missing_citations] == [("22", 1)]


def test_multi_source_guard_does_not_merge_field_values_from_different_entities():
    question = "What enrollment counts are reported for Cedar Trial?"
    passages = [
        {"document_id": 11, "filename": "cedar.pdf", "page_number": 1,
         "text": "Entity: Cedar Trial\nEnrollment | 40"},
        {"document_id": 33, "filename": "birch.pdf", "page_number": 1,
         "text": "Entity: Birch Trial\nEnrollment | 44"},
    ]

    assert check_multi_source_completeness(question, "Cedar reports 40.", passages) is None


def test_multi_source_guard_requires_explicit_entity_identity():
    question = "What enrollment counts are reported for Cedar Trial?"
    passages = [
        {"document_id": 11, "filename": "a.pdf", "page_number": 1,
         "text": "Enrollment | 40"},
        {"document_id": 22, "filename": "b.pdf", "page_number": 1,
         "text": "Enrollment | 44"},
    ]

    assert check_multi_source_completeness(question, "40 and 44", passages) is None


def test_qa_prediction_adapter_maps_only_chain_outputs_and_keeps_unsupported_empty():
    questions = {item["id"]: item["question"] for item in GROUND_TRUTH["qa_pairs"]}
    passages = {
        questions["cedar-enrollment-disagreement"]: [
            {"document_id": 11, "filename": "synthetic_cedar_a.pdf", "page_number": 1,
             "text": "| Enrollment | 40 |", "score": 0.8},
            {"document_id": 22, "filename": "synthetic_cedar_b.pdf", "page_number": 1,
             "text": "| Enrollment | 44 |", "score": 0.7},
        ],
        questions["cedar-a-score-change"]: [{
            "document_id": 11, "filename": "synthetic_cedar_a.pdf", "page_number": 2,
            "text": "Reported score change: +3 points", "score": 0.9,
        }],
        questions["unsupported-biomarker-question"]: [],
    }

    class QuestionAwareRetriever(StubRetriever):
        async def retrieve(self, query, top_k=5, document_ids=None, min_score=0.0,
                           workspace_ids=None):
            return passages[query][:top_k]

    recorded = RecordingRetriever(QuestionAwareRetriever([]))
    model = StubGroq("Evidence answer [Doc 11, Page 2]")
    chain = QAChain(recorded, model)
    answers, citations, retrieval, qa_evidence = asyncio.run(collect_qa_predictions(
        GROUND_TRUTH, chain,
        {11: "synthetic_cedar_a.pdf", 22: "synthetic_cedar_b.pdf"},
        top_k=5,
    ))

    assert answers["cedar-a-score-change"] == "Evidence answer [synthetic_cedar_a.pdf, Page 2]"
    assert citations["cedar-a-score-change"][0] == {
        "document_key": "synthetic_cedar_a.pdf", "page_number": 2,
    }
    assert retrieval["cedar-enrollment-disagreement"][1]["document_key"] == "synthetic_cedar_b.pdf"
    assert retrieval["cedar-enrollment-disagreement"][1]["page_number"] == 1
    assert "do not establish" in answers["unsupported-biomarker-question"].casefold()
    assert citations["unsupported-biomarker-question"] == []
    assert model.calls == 2


def test_evaluator_reports_missing_answer_and_citation_evidence():
    predictions = {
        "answers": {},
        "citations": {},
        "component_status": {
            "answers": {"available": True, "method": "test prediction source"},
            "citations": {"available": True, "method": "test prediction source"},
        },
    }
    report = evaluate(GROUND_TRUTH, predictions)
    answer = report["metrics"]["answer_exact_match"]
    citation_recall = report["metrics"]["citation_page_recall"]
    assert (answer["numerator"], answer["denominator"]) == (0, 3)
    assert answer["missing_predictions"] == 3
    assert citation_recall["numerator"] == 0
    assert citation_recall["denominator"] == 3
    assert citation_recall["missing_predictions"] == 3


def test_retrieval_only_prediction_keeps_answer_metric_unavailable():
    predictions = {
        "retrieval": {qa["id"]: [] for qa in GROUND_TRUTH["qa_pairs"]},
        "component_status": {"retrieval": {"available": True, "method": "retrieval only"}},
    }
    report = evaluate(GROUND_TRUTH, predictions)
    metric = report["metrics"]["answer_exact_match"]
    assert metric["status"] == "unavailable"
    assert metric["numerator"] is None
    assert metric["denominator"] == 3
    assert metric["reason"] == "answer predictions not supplied"


def test_evaluator_separates_wrong_and_invalid_answers_and_citations():
    first = GROUND_TRUTH["qa_pairs"][0]
    predictions = {
        "answers": {
            first["id"]: "not the expected answer",
            "cedar-a-score-change": None,
        },
        "citations": {
            first["id"]: [
                {"document_key": "synthetic_cedar_a.pdf", "page_number": 1},
                {"document_key": "synthetic_cedar_b.pdf", "page_number": 99},
                {"document_key": "synthetic_cedar_b.pdf", "page_number": 0},
            ],
            "cedar-a-score-change": [],
            "unsupported-biomarker-question": [],
        },
        "component_status": {
            "answers": {"available": True, "method": "test prediction source"},
            "citations": {"available": True, "method": "test prediction source"},
        },
    }
    report = evaluate(GROUND_TRUTH, predictions)
    answer = report["metrics"]["answer_exact_match"]
    citation_precision = report["metrics"]["citation_page_correctness"]
    citation_recall = report["metrics"]["citation_page_recall"]
    assert answer["incorrect_predictions"] == 1
    assert answer["invalid_predictions"] == 1
    assert answer["missing_predictions"] == 1
    assert citation_precision["numerator"] == 1
    assert citation_precision["denominator"] == 2
    assert citation_precision["incorrect_predictions"] == 1
    assert citation_precision["invalid_predictions"] == 1
    assert citation_recall["incorrect_predictions"] == 2
    assert citation_recall["invalid_predictions"] == 1


def test_evaluator_counts_malformed_per_query_answer_and_citation_shapes_as_invalid():
    first = GROUND_TRUTH["qa_pairs"][0]
    predictions = {
        "answers": {first["id"]: ["not a string answer"]},
        "citations": {first["id"]: {"document_key": "synthetic_cedar_a.pdf", "page_number": 1}},
        "component_status": {
            "answers": {"available": True, "method": "test prediction source"},
            "citations": {"available": True, "method": "test prediction source"},
        },
    }
    report = evaluate(GROUND_TRUTH, predictions)
    assert report["metrics"]["answer_exact_match"]["invalid_predictions"] == 1
    assert report["metrics"]["citation_page_correctness"]["invalid_predictions"] == 1
    assert report["metrics"]["citation_page_recall"]["incorrect_predictions"] == 2


def test_project_env_database_override_is_replaced_before_app_configuration(tmp_path, monkeypatch):
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=sqlite+aiosqlite:///./data/documind.db\nGROQ_API_KEY=fake-test-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///./some-other-db.sqlite")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    _prepare_qa_environment(isolated, dotenv_path=env_file)

    from sqlalchemy.engine import make_url

    configured_db = Path(make_url(os.environ["DATABASE_URL"]).database).resolve()
    assert configured_db == (isolated / "synthetic.sqlite").resolve()
    assert os.environ["GROQ_API_KEY"] == "fake-test-key"
    for name in ("UPLOAD_DIR", "PROCESSED_DIR", "VECTOR_INDEX_DIR", "EXPORT_DIR"):
        assert Path(os.environ[name]).resolve().is_relative_to(isolated.resolve())


def test_isolation_validator_rejects_database_path_outside_work_directory(tmp_path):
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    outside = tmp_path / "user-data.sqlite"
    settings = SimpleNamespace(
        DATABASE_URL=f"sqlite+aiosqlite:///{outside.as_posix()}",
        UPLOAD_DIR=isolated / "uploads",
        PROCESSED_DIR=isolated / "processed",
        VECTOR_INDEX_DIR=isolated / "vector_index",
        EXPORT_DIR=isolated / "exports",
    )
    engine = SimpleNamespace(url=settings.DATABASE_URL)

    with pytest.raises(RetrievalEvaluationError, match="Database configuration escaped"):
        _validate_isolated_configuration(settings, engine, isolated)


def test_groq_bad_request_logs_bounded_safe_diagnostics_and_reraises(monkeypatch):
    response = httpx.Response(
        400,
        json={"error": {
            "message": "Invalid request with credential gsk_1234567890SECRET "
            "and key fake-client-key " + "x" * 400,
            "type": "invalid_request_error",
            "code": "model_not_found",
        }},
        headers={"x-request-id": "req_fake_123"},
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )
    provider_error = BadRequestError("Error 400", response=response, body=response.json())
    client = groq_client_module.GroqClient(api_key="fake-client-key", model="fake-model-id")

    class FakeCompletions:
        @staticmethod
        def create(**kwargs):
            raise provider_error

    client.client.chat.completions = FakeCompletions()
    records = []
    monkeypatch.setattr(
        groq_client_module.logger,
        "warning",
        lambda template, *args: records.append(template.format(*args)),
    )

    with pytest.raises(BadRequestError):
        asyncio.run(client.complete("synthetic prompt", system_prompt="synthetic system"))

    assert len(records) == 1
    diagnostic = records[0]
    assert "status=400" in diagnostic
    assert "code=model_not_found" in diagnostic
    assert "request_id=req_fake_123" in diagnostic
    assert "model=fake-model-id" in diagnostic
    assert "Invalid request with credential" in diagnostic
    assert "gsk_1234567890SECRET" not in diagnostic
    assert "fake-client-key" not in diagnostic
    assert len(diagnostic.rsplit("message=", 1)[-1]) <= 240


def test_failed_qa_query_aborts_prediction_collection_instead_of_returning_partial_results():
    class FailingChain:
        retriever = SimpleNamespace(last_results=[])

        async def answer(self, **kwargs):
            raise RuntimeError("provider rejected request")

    query = GROUND_TRUTH["qa_pairs"][0]
    one_query_labels = {"qa_pairs": [query]}
    with pytest.raises(RetrievalEvaluationError, match="QAChain failed for query"):
        asyncio.run(collect_qa_predictions(
            one_query_labels,
            FailingChain(),
            {11: query["document_keys"][0], 22: query["document_keys"][1]},
        ))


def test_qa_citations_are_explicit_only_concise_and_mapped_to_supporting_source_pages():
    questions = {qa["id"]: qa["question"] for qa in GROUND_TRUTH["qa_pairs"]}
    results = {
        questions["cedar-enrollment-disagreement"]: [
            {"document_id": 11, "filename": "synthetic_cedar_a.pdf", "page_number": 1,
             "text": "| Enrollment | 40 |", "score": 0.8},
            {"document_id": 22, "filename": "synthetic_cedar_b.pdf", "page_number": 1,
             "text": "| Enrollment | 44 |", "score": 0.7},
        ],
        questions["cedar-a-score-change"]: [
            {"document_id": 11, "filename": "synthetic_cedar_a.pdf", "page_number": 2,
             "text": "Reported score change: +3 points", "score": 0.9},
            {"document_id": 11, "filename": "synthetic_cedar_a.pdf", "page_number": 1,
             "text": "| Enrollment | 40 |", "score": 0.4},
        ],
        questions["unsupported-biomarker-question"]: [
            {"document_id": 11, "filename": "synthetic_cedar_a.pdf", "page_number": 1,
             "text": "| Enrollment | 40 |", "score": 0.6},
            {"document_id": 11, "filename": "synthetic_cedar_a.pdf", "page_number": 2,
             "text": "Reported score change: +3 points", "score": 0.5},
        ],
    }
    answers_by_question = {
        questions["cedar-enrollment-disagreement"]:
            "Cedar Trial A reports enrollment of 40 [Doc 11, Page 1]. "
            "Cedar Trial B reports enrollment of 44 [Doc 22, Page 1]. "
            "The source documents disagree.",
        questions["cedar-a-score-change"]:
            "Cedar Trial A reports a score change of +3 points. 【Doc 11, Page 2】",
        questions["unsupported-biomarker-question"]:
            "The available documents do not establish the answer.",
    }

    class QuestionAwareRetriever(StubRetriever):
        async def retrieve(self, query, top_k=5, document_ids=None, min_score=0.0,
                           workspace_ids=None):
            return results[query][:top_k]

        @staticmethod
        def format_context(passages):
            return "\n".join(
                f"[Doc {passage['document_id']}, Page {passage['page_number']}] {passage['text']}"
                for passage in passages
            )

    class QuestionAwareModel:
        def __init__(self):
            self.prompts = []
            self.system_prompts = []

        async def complete(self, prompt, system_prompt=""):
            self.prompts.append(prompt)
            self.system_prompts.append(system_prompt)
            question = next(question for question in answers_by_question if question in prompt)
            return answers_by_question[question]

    retriever = RecordingRetriever(QuestionAwareRetriever([]))
    model = QuestionAwareModel()
    chain = QAChain(retriever, model)
    answers, citations, retrieved, qa_evidence = asyncio.run(collect_qa_predictions(
        GROUND_TRUTH, chain,
        {11: "synthetic_cedar_a.pdf", 22: "synthetic_cedar_b.pdf"},
        top_k=5,
    ))
    predictions = make_prediction_document(
        answers, citations, retrieved, qa_evidence, top_k=5
    )
    report = evaluate(GROUND_TRUTH, predictions)

    enrollment_answer = answers["cedar-enrollment-disagreement"]
    # Check factual coverage independently from citation attribution.
    assert "cedar trial a reports enrollment of 40" in enrollment_answer.casefold()
    assert "cedar trial b reports enrollment of 44" in enrollment_answer.casefold()
    assert "source documents disagree" in enrollment_answer.casefold()
    # Each reported value must carry its own source's page citation.
    assert "40 [synthetic_cedar_a.pdf, Page 1]" in enrollment_answer
    assert "44 [synthetic_cedar_b.pdf, Page 1]" in enrollment_answer

    score_answer = answers["cedar-a-score-change"]
    assert "+3 points" in score_answer
    assert "[synthetic_cedar_a.pdf, Page 2]" in score_answer
    assert len(score_answer) < 100
    assert "The available documents do not establish the answer." == answers[
        "unsupported-biomarker-question"
    ]
    assert citations["cedar-enrollment-disagreement"] == [
        {"document_key": "synthetic_cedar_a.pdf", "page_number": 1},
        {"document_key": "synthetic_cedar_b.pdf", "page_number": 1},
    ]
    assert citations["cedar-a-score-change"] == [
        {"document_key": "synthetic_cedar_a.pdf", "page_number": 2},
    ]
    assert citations["unsupported-biomarker-question"] == []
    assert report["metrics"]["citation_page_correctness"]["numerator"] == 3
    assert report["metrics"]["citation_page_correctness"]["denominator"] == 3
    assert report["metrics"]["citation_page_recall"]["numerator"] == 3
    assert report["metrics"]["citation_page_recall"]["denominator"] == 3
    assert all("do not cite every retrieved passage" in prompt.casefold() for prompt in model.system_prompts)
    assert all("report every distinct supported value" in prompt.casefold() for prompt in model.system_prompts)
    assert all("state the disagreement explicitly" in prompt.casefold() for prompt in model.system_prompts)
    assert all("provide a detailed answer" not in prompt.casefold() for prompt in model.prompts)
    enrollment_prompt = next(
        prompt for prompt in model.prompts
        if questions["cedar-enrollment-disagreement"] in prompt
    )
    assert "| Enrollment | 40 |" in enrollment_prompt
    assert "| Enrollment | 44 |" in enrollment_prompt
    assert "respond exactly" in QA_SYSTEM_PROMPT.casefold()
    assert "concisely" in QA_PROMPT.casefold()


def test_unretrieved_ascii_and_fullwidth_doc_citations_are_removed():
    passages = [{
        "document_id": 11,
        "filename": "synthetic_cedar_a.pdf",
        "page_number": 2,
        "text": "Reported score change: +3 points",
    }]
    extractor = QAChain(StubRetriever(passages), StubGroq("unused")).citation_extractor

    cleaned = extractor.remove_unretrieved_references(
        "Supported [Doc 11, Page 2]. Unsupported 【Doc 22, Page 9】.", passages
    )

    assert cleaned == "Supported [synthetic_cedar_a.pdf, Page 2]. Unsupported ."
