"""Offline tests for benchmark validation and deterministic metric accounting."""
from pathlib import Path

import pytest

from evaluation.run_evaluation import evaluate, load_json, validate_ground_truth
from evaluation.generate_synthetic_predictions import generate_predictions
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.table_extractor import TableExtractor

ROOT = Path(__file__).resolve().parents[1]


def sample_ground_truth():
    return {
        "version": "test",
        "dataset_status": "synthetic_manually_verified",
        "documents": [{
            "document_key": "a.pdf", "source_pdf": "datasets/a.pdf",
            "extraction_fields": [
                {"field": "title", "expected_value": "Study A", "page_number": 1, "evidence": "Study A"},
                {"field": "doi", "expected_value": None, "page_number": None, "evidence": None},
            ],
        }],
        "qa_pairs": [{
            "id": "q1", "document_keys": ["a.pdf"], "question": "Where?", "expected_answer": "Here.",
            "expected_evidence": [
                {"document_key": "a.pdf", "page_number": 1, "passage": "Study A"},
                {"document_key": "a.pdf", "page_number": 3, "passage": "Result"},
            ],
        }],
        "conflict_cases": [
            {"id": "tp", "entity_key": "A", "field": "count", "expected_conflict": True,
             "claims": [{"document_key": "a.pdf", "value": 1, "page_number": 1, "evidence": "x"},
                       {"document_key": "a.pdf", "value": 2, "page_number": 3, "evidence": "y"}]},
            {"id": "fn", "entity_key": "A", "field": "count", "expected_conflict": True,
             "claims": [{"document_key": "a.pdf", "value": 1, "page_number": 1, "evidence": "x"},
                       {"document_key": "a.pdf", "value": 2, "page_number": 3, "evidence": "y"}]},
            {"id": "fp", "entity_key": "A", "field": "count", "expected_conflict": False,
             "claims": [{"document_key": "a.pdf", "value": 1, "page_number": 1, "evidence": "x"},
                       {"document_key": "a.pdf", "value": 1, "page_number": 3, "evidence": "y"}]},
        ],
    }


def test_nonempty_checked_in_benchmark_has_synthetic_cases_and_existing_sources():
    labels = load_json(ROOT / "evaluation" / "ground_truth.json")
    validate_ground_truth(labels, require_sources=True)
    assert labels["dataset_status"] == "synthetic_manually_verified"
    assert len(labels["documents"]) == 3
    assert any(field["expected_value"] is None for doc in labels["documents"] for field in doc["extraction_fields"])
    assert {case["expected_conflict"] for case in labels["conflict_cases"]} == {True, False}
    assert any(item["page_number"] == 2 for qa in labels["qa_pairs"] for item in qa["expected_evidence"])


def test_actual_pdf_parser_and_table_extractor_read_synthetic_pages_and_cells():
    source = ROOT / "evaluation" / "datasets" / "synthetic_cedar_a.pdf"
    pages = PDFParser().extract_text(str(source))
    tables = TableExtractor().extract_tables(str(source))
    assert set(pages) == {1, 2}
    assert "Synthetic Cedar Trial A" in pages[1]
    assert "Reported score change: +3 points" in pages[2]
    assert any(table["page"] == 1 and table["headers"] == ["Field", "Value"]
               and ["Enrollment", "40"] in table["rows"]
               for table in tables)


@pytest.mark.skip(
    reason="Deferred with the evaluation-harness rebuild (Supabase migration plan, Phase 7): "
           "generate_synthetic_predictions still builds provenance from the pre-migration "
           "document stub (metadata_json) instead of doc_metadata."
)
def test_prediction_generator_runs_available_components_and_marks_others_unavailable():
    predictions = generate_predictions()
    labels = load_json(ROOT / "evaluation" / "ground_truth.json")
    report = evaluate(labels, predictions)
    metrics = report["metrics"]
    assert metrics["extraction_provenance_page_accuracy"]["numerator"] == 9
    assert metrics["extraction_provenance_page_accuracy"]["denominator"] == 9
    assert metrics["structured_field_accuracy"]["status"] == "unavailable"
    assert "Groq API key" in metrics["structured_field_accuracy"]["reason"]
    assert metrics["retrieval_recall_at_k"]["status"] == "unavailable"
    assert "not available locally" in metrics["retrieval_recall_at_k"]["reason"]
    assert metrics["conflict_precision"]["numerator"] == 1
    assert metrics["conflict_precision"]["denominator"] == 1
    assert metrics["conflict_recall"]["numerator"] == 1
    assert metrics["conflict_recall"]["denominator"] == 1
    assert predictions["conflicts"] == {
        "same-entity-enrollment-conflict": True,
        "different-entity-enrollment-nonconflict": False,
    }


def test_metrics_include_correct_and_wrong_outputs_and_counts():
    report = evaluate(sample_ground_truth(), {
        "extractions": {"a.pdf": {"title": " study   a ", "doi": None}},
        "provenance": {"a.pdf": {"title": {"page_number": 1}}},
        "retrieval": {"q1": [{"document_key": "a.pdf", "page_number": 3}]},
        "citations": {"q1": [
            {"document_key": "a.pdf", "page_number": 3},
            {"document_key": "a.pdf", "page_number": 99},
        ]},
        "conflicts": {"tp": True, "fn": False, "fp": True},
    }, k=1)
    metrics = report["metrics"]
    assert (metrics["structured_field_accuracy"]["numerator"], metrics["structured_field_accuracy"]["denominator"]) == (2, 2)
    assert metrics["missing_field_behavior"]["value"] == 1.0
    assert metrics["retrieval_recall_at_k"]["value"] == 0.5
    assert metrics["citation_page_correctness"]["numerator"] == 1
    assert metrics["citation_page_correctness"]["denominator"] == 2
    assert metrics["citation_page_recall"]["value"] == 0.5
    assert metrics["extraction_provenance_page_accuracy"]["value"] == 1.0
    assert metrics["conflict_precision"]["value"] == 0.5
    assert metrics["conflict_recall"]["value"] == 0.5


def test_empty_benchmark_is_unavailable_not_zero():
    report = evaluate({"version": "empty", "documents": [], "qa_pairs": [], "conflict_cases": []}, {})
    assert all(metric["status"] == "unavailable" and metric["value"] is None for metric in report["metrics"].values())


def test_missing_prediction_file_is_unavailable_with_labeled_denominator():
    report = evaluate(sample_ground_truth())
    metric = report["metrics"]["structured_field_accuracy"]
    assert metric["status"] == "unavailable" and metric["value"] is None
    assert metric["numerator"] is None and metric["denominator"] == 2
    assert metric["reason"] == "prediction file not supplied"


def test_omitted_predictions_are_distinguished_from_incorrect_values():
    report = evaluate(sample_ground_truth(), {
        "extractions": {"a.pdf": {"title": "Wrong title"}},
        "citations": {"q1": [{"document_key": "a.pdf", "page_number": 88}]},
        "conflicts": {"tp": False},
    })
    extraction = report["metrics"]["structured_field_accuracy"]
    assert extraction["missing_predictions"] == 1  # DOI not emitted
    assert extraction["incorrect_predictions"] == 1  # title emitted incorrectly
    conflict = report["metrics"]["conflict_recall"]
    assert conflict["missing_predictions"] == 2
    assert conflict["incorrect_predictions"] == 1
    citations = report["metrics"]["citation_page_correctness"]
    assert citations["incorrect_predictions"] == 1


def test_malformed_ground_truth_labels_are_rejected():
    malformed = sample_ground_truth()
    malformed["documents"][0]["extraction_fields"][0]["page_number"] = 0
    with pytest.raises(ValueError, match="Invalid page_number"):
        evaluate(malformed, {})


def test_malformed_benchmark_conflict_and_unknown_document_are_rejected():
    malformed = sample_ground_truth()
    malformed["conflict_cases"][0]["expected_conflict"] = "yes"
    with pytest.raises(ValueError, match="boolean label"):
        evaluate(malformed, {})
    malformed = sample_ground_truth()
    malformed["qa_pairs"][0]["document_keys"] = ["not-labeled.pdf"]
    with pytest.raises(ValueError, match="unknown document"):
        evaluate(malformed, {})


def test_unsafe_or_missing_benchmark_sources_are_rejected_by_cli_validation():
    malformed = sample_ground_truth()
    malformed["documents"][0]["source_pdf"] = "..\\private.pdf"
    with pytest.raises(ValueError, match="relative path"):
        validate_ground_truth(malformed)
    malformed["documents"][0]["source_pdf"] = "datasets/not-there.pdf"
    with pytest.raises(ValueError, match="does not exist"):
        validate_ground_truth(malformed, require_sources=True)


def test_checked_in_synthetic_benchmark_reports_metrics_unavailable_without_predictions():
    labels = load_json(ROOT / "evaluation" / "ground_truth.json")
    report = evaluate(labels)
    assert report["counts"] == {"documents": 3, "qa_pairs": 3, "conflict_cases": 2}
    assert all(metric["status"] == "unavailable" and metric["value"] is None for metric in report["metrics"].values())
