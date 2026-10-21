"""Offline tests for retrieval-only synthetic evaluation generation."""
from pathlib import Path

import pytest

from evaluation.generate_retrieval_predictions import (
    RetrievalEvaluationError,
    collect_retrieval_outputs,
    collect_retrieval_predictions,
    make_prediction_document,
    _prepare_work_dir,
)
from evaluation.run_evaluation import evaluate, load_json


ROOT = Path(__file__).resolve().parents[1]
LABELS = load_json(ROOT / "evaluation" / "ground_truth.json")
INDEX_METADATA = [
    {"document_id": 101, "filename": "synthetic_cedar_a.pdf", "page_number": 1,
     "chunk_id": "a1", "source_type": "text"},
    {"document_id": 101, "filename": "synthetic_cedar_a.pdf", "page_number": 2,
     "chunk_id": "a2", "source_type": "text"},
    {"document_id": 202, "filename": "synthetic_cedar_b.pdf", "page_number": 1,
     "chunk_id": "b1", "source_type": "table"},
    {"document_id": 303, "filename": "synthetic_birch.pdf", "page_number": 1,
     "chunk_id": "c1", "source_type": "text"},
]


class FakeRetriever:
    def __init__(self, results_by_question):
        self.results_by_question = results_by_question
        self.calls = []

    def retrieve(self, *, query, top_k, document_ids):
        self.calls.append((query, top_k, document_ids))
        return self.results_by_question.get(query, [])[:top_k]


def test_predictions_map_persisted_document_ids_to_filenames_and_keep_actual_pages():
    qa = LABELS["qa_pairs"]
    retriever = FakeRetriever({
        qa[0]["question"]: [
            {"document_id": 202, "page_number": 1, "chunk_id": "b1", "source_type": "table", "score": 0.8},
            {"document_id": 101, "page_number": 2, "filename": "synthetic_cedar_a.pdf", "score": 0.7},
        ],
        qa[1]["question"]: [
            {"document_id": 101, "page_number": 2, "filename": "synthetic_cedar_a.pdf"},
        ],
    })

    predictions = collect_retrieval_predictions(LABELS, retriever, INDEX_METADATA, top_k=5)
    first = predictions[qa[0]["id"]]
    assert first == [
        {"document_key": "synthetic_cedar_b.pdf", "page_number": 1, "rank": 1,
         "chunk_id": "b1", "source_type": "table", "score": 0.8},
        {"document_key": "synthetic_cedar_a.pdf", "page_number": 2, "rank": 2, "score": 0.7},
    ]
    assert predictions[qa[1]["id"]][0]["page_number"] == 2
    assert predictions[qa[2]["id"]] == []
    assert retriever.calls[0][2] == [101, 202]
    assert retriever.calls[1][2] == [101]


def test_collector_never_uses_expected_answers_or_expected_evidence_for_prediction():
    labels = {
        "documents": [{"document_key": "synthetic_cedar_a.pdf"}],
        "qa_pairs": [{"id": "q", "question": "What is reported?",
                      "document_keys": ["synthetic_cedar_a.pdf"],
                      "expected_answer": "LABEL MUST NOT BE USED",
                      "expected_evidence": [{"document_key": "synthetic_cedar_a.pdf", "page_number": 99}]}],
    }
    retriever = FakeRetriever({"What is reported?": [{"document_id": 101, "page_number": 2}]})
    result = collect_retrieval_predictions(labels, retriever, INDEX_METADATA[:2])
    assert result == {"q": [{"document_key": "synthetic_cedar_a.pdf", "page_number": 2, "rank": 1}]}


def test_empty_index_and_missing_benchmark_documents_are_explicit_errors():
    with pytest.raises(RetrievalEvaluationError, match="index is empty"):
        collect_retrieval_predictions(LABELS, FakeRetriever({}), [])
    with pytest.raises(RetrievalEvaluationError, match="missing benchmark documents"):
        collect_retrieval_predictions(LABELS, FakeRetriever({}), INDEX_METADATA[:-1])


@pytest.mark.parametrize("result", [
    None,
    {"document_id": 101, "page_number": 0},
    {"document_id": 999, "page_number": 1},
    {"document_id": 101, "page_number": 1, "filename": "wrong.pdf"},
    {"document_id": 303, "page_number": 1},  # Outside the selected Cedar-only scope.
])
def test_malformed_or_out_of_scope_retriever_rows_are_rejected(result):
    question = LABELS["qa_pairs"][1]["question"]
    retriever = FakeRetriever({question: [result]})
    with pytest.raises(RetrievalEvaluationError):
        collect_retrieval_predictions(LABELS, retriever, INDEX_METADATA)


def test_missing_and_invalid_retrieval_rows_are_reported_separately():
    predictions = make_prediction_document({
        "cedar-enrollment-disagreement": [
            {"document_key": "synthetic_cedar_a.pdf", "page_number": 1, "rank": 1},
            {"document_key": "synthetic_cedar_b.pdf", "page_number": 0, "rank": 2},
        ],
    }, top_k=5)
    report = evaluate(LABELS, predictions, k=5)
    metric = report["metrics"]["retrieval_recall_at_k"]
    assert metric["numerator"] == 1
    assert metric["denominator"] == 3
    assert metric["missing_predictions"] == 1
    assert metric["incorrect_predictions"] == 1
    assert metric["invalid_predictions"] == 1
    assert report["metrics"]["structured_field_accuracy"]["status"] == "unavailable"
    assert report["metrics"]["citation_page_recall"]["status"] == "unavailable"


def test_missing_query_predictions_count_expected_pages_separately():
    predictions = make_prediction_document({}, top_k=5)
    metric = evaluate(LABELS, predictions)["metrics"]["retrieval_recall_at_k"]
    assert metric["numerator"] == 0
    assert metric["denominator"] == 3
    assert metric["missing_predictions"] == 3
    assert metric["invalid_predictions"] == 0


def test_evaluation_checks_labeled_passages_and_expanded_table_evidence_separately():
    qa = LABELS["qa_pairs"]
    initial_results = {
        qa[0]["question"]: [
            {"document_id": 101, "filename": "synthetic_cedar_a.pdf", "page_number": 1,
             "chunk_id": "a-text", "source_type": "text",
             "text": "Entity: Cedar Trial\nEnrollment", "score": 0.8},
            {"document_id": 202, "filename": "synthetic_cedar_b.pdf", "page_number": 1,
             "chunk_id": "b-text", "source_type": "text",
             "text": "Entity: Cedar Trial\nEnrollment", "score": 0.75},
            {"document_id": 202, "filename": "synthetic_cedar_b.pdf", "page_number": 1,
             "chunk_id": "b-table", "source_type": "table",
             "text": "| Field | Value |\n| --- | --- |\n| Enrollment | 44 |", "score": 0.7},
        ],
        qa[1]["question"]: [{
            "document_id": 101, "filename": "synthetic_cedar_a.pdf", "page_number": 2,
            "chunk_id": "a-result", "source_type": "text",
            "text": "Reported score change: +3 points", "score": 0.9,
        }],
        qa[2]["question"]: [],
    }
    table_rows = [
        {"document_id": 101, "filename": "synthetic_cedar_a.pdf", "page_number": 1,
         "chunk_id": "a-table", "source_type": "table",
         "text": "| Field | Value |\n| --- | --- |\n| Enrollment | 40 |"},
        {"document_id": 202, "filename": "synthetic_cedar_b.pdf", "page_number": 1,
         "chunk_id": "b-table", "source_type": "table",
         "text": "| Field | Value |\n| --- | --- |\n| Enrollment | 44 |"},
    ]

    class TableAwareFakeRetriever(FakeRetriever):
        def retrieve_table_evidence(self, field, document_ids, source_pages=None):
            allowed_pages = set(source_pages or ())
            return [
                row for row in table_rows
                if row["document_id"] in document_ids
                and (not allowed_pages or (row["document_id"], row["page_number"]) in allowed_pages)
                and field.casefold() in row["text"].casefold()
            ]

    retriever = TableAwareFakeRetriever(initial_results)
    top_k, qa_evidence = collect_retrieval_outputs(LABELS, retriever, INDEX_METADATA, top_k=5)
    cedar_table_rows = {
        (row["document_key"], row["page_number"], row["evidence_text"])
        for row in qa_evidence[qa[0]["id"]]
        if row.get("source_type") == "table"
    }
    assert any(key == "synthetic_cedar_a.pdf" and page == 1 and "Enrollment | 40" in text
               for key, page, text in cedar_table_rows)
    assert any(key == "synthetic_cedar_b.pdf" and page == 1 and "Enrollment | 44" in text
               for key, page, text in cedar_table_rows)
    predictions = make_prediction_document(top_k, qa_evidence=qa_evidence, top_k=5)
    report = evaluate(LABELS, predictions, k=5)
    metrics = report["metrics"]

    assert metrics["retrieval_recall_at_k"]["numerator"] == 3
    assert metrics["retrieval_recall_at_k"]["denominator"] == 3
    assert metrics["retrieval_evidence_recall_at_k"]["numerator"] == 2
    assert metrics["retrieval_evidence_recall_at_k"]["denominator"] == 3
    assert metrics["retrieval_table_evidence_recall_at_k"]["numerator"] == 1
    assert metrics["retrieval_table_evidence_recall_at_k"]["denominator"] == 2
    assert metrics["qa_context_evidence_recall"]["numerator"] == 3
    assert metrics["qa_context_evidence_recall"]["denominator"] == 3
    assert metrics["qa_context_table_evidence_recall"]["numerator"] == 2
    assert metrics["qa_context_table_evidence_recall"]["denominator"] == 2


def test_evidence_recall_reports_missing_predictions_and_invalid_evidence_text():
    predictions = make_prediction_document({
        "cedar-enrollment-disagreement": [
            {"document_key": "synthetic_cedar_a.pdf", "page_number": 1, "rank": 1,
             "source_type": "table", "evidence_text": 25},
        ],
    }, qa_evidence={}, top_k=5)
    report = evaluate(LABELS, predictions, k=5)
    retrieval_evidence = report["metrics"]["retrieval_evidence_recall_at_k"]
    table_evidence = report["metrics"]["retrieval_table_evidence_recall_at_k"]
    context_evidence = report["metrics"]["qa_context_evidence_recall"]

    assert retrieval_evidence["missing_predictions"] == 1
    assert retrieval_evidence["invalid_predictions"] == 1
    assert table_evidence["missing_predictions"] == 0
    assert table_evidence["incorrect_predictions"] == 2
    assert table_evidence["invalid_predictions"] == 1
    assert context_evidence["missing_predictions"] == 3


def test_work_dir_refuses_repository_and_private_data_locations(tmp_path):
    with pytest.raises(RetrievalEvaluationError, match="outside the repository"):
        _prepare_work_dir(ROOT / "evaluation" / "should-not-be-created")
    with pytest.raises(RetrievalEvaluationError, match="inside the normal data/"):
        _prepare_work_dir(ROOT / "data" / "should-not-be-created")
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "preserve.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(RetrievalEvaluationError, match="non-empty work directory"):
        _prepare_work_dir(occupied)
    assert (occupied / "preserve.txt").read_text(encoding="utf-8") == "keep"


def test_embedding_wrapper_can_force_local_only_loading(monkeypatch):
    import app.rag.embeddings as embeddings

    calls = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, *, local_files_only):
            calls.append((model_name, local_files_only))

        def get_sentence_embedding_dimension(self):
            return 384

    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeSentenceTransformer)
    model = embeddings.EmbeddingModel("local/model", local_files_only=True)
    assert model.dimension == 384
    assert calls == [("local/model", True)]
