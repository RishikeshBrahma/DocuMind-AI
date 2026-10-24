"""Offline tests for the isolated retrieval-strategy benchmark helpers."""
from evaluation.compare_retrieval_strategies import (
    enrollment_alias_query,
    enrollment_intent,
    field_aware_context,
    requested_field,
    requested_fields,
    requested_documents,
)
from evaluation.run_evaluation import load_json, validate_ground_truth

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIELD_LABELS = load_json(ROOT / "evaluation" / "ground_truth.field-aware-generalization.json")


def test_enrollment_aliases_expand_query_but_followup_count_does_not():
    phrase = "How many individuals took part in Maple Trial?"
    assert "enrollment enrolled participant count" in enrollment_alias_query(phrase)
    assert enrollment_intent(phrase)

    completion_question = "How many participants completed follow-up in Cedar Trial A?"
    assert enrollment_alias_query(completion_question) == completion_question
    assert not enrollment_intent(completion_question)


def test_entity_selection_distinguishes_similar_titles_and_respects_scope():
    titles = {
        1: ["Cedar Trial A", "SYN-CEDAR-A"],
        2: ["Cedar Trial B", "SYN-CEDAR-B"],
        3: ["Birch Trial", "SYN-BIRCH"],
    }

    assert requested_documents(
        "Compare Cedar Trial B and Birch Trial", [1, 2, 3], titles
    ) == [2, 3]
    # A title mentioned by the question is still excluded if outside scope.
    assert requested_documents(
        "Compare Cedar Trial A and Birch Trial", [2, 3], titles
    ) == [3]
    assert requested_documents(
        "Compare SYN-CEDAR-A with SYN-CEDAR-B", [1, 2, 3], titles
    ) == [1, 2]
    parent_and_siblings = {
        11: ["Cedar Trial", "Cedar Trial A"],
        22: ["Cedar Trial", "Cedar Trial B"],
        33: ["Birch Trial"],
    }
    assert requested_documents(
        "Compare Cedar Trial A and Birch Trial", [11, 22, 33], parent_and_siblings
    ) == [11, 33]
    assert requested_documents(
        "Compare Cedar Trial A and Cedar Trial B", [11, 22], parent_and_siblings
    ) == [11, 22]


def test_field_resolver_maps_synonyms_without_treating_numbers_as_interchangeable():
    assert requested_field("How many participants are listed for Cedar Trial A?") == "Enrollment"
    assert requested_field("How many individuals took part in Maple Trial?") == "Enrollment"
    assert requested_field("What score change is reported for Cedar Trial A?") == "Score Change"
    assert requested_field("How many participants completed follow-up in Cedar Trial A?") is None
    assert requested_field("Which biomarker was measured in Cedar Trial A?") is None
    assert requested_fields("What enrollment and score change are reported for Maple Trial?") == (
        "Enrollment", "Score Change"
    )


class _FieldEvidenceRetriever:
    def __init__(self, rows):
        self.rows = rows
        self.lookups = []

    def retrieve_table_evidence(self, field, document_ids):
        self.lookups.append((field, tuple(document_ids)))
        return [row for row in self.rows if row["document_id"] in document_ids]


def test_score_change_filters_an_enrollment_row_for_the_same_entity():
    score = {
        "document_id": 2, "page_number": 2, "chunk_id": "score-b",
        "source_type": "text", "text": "Reported score change: +4 points",
    }
    enrollment = {
        "document_id": 2, "page_number": 1, "chunk_id": "enrollment-b",
        "source_type": "table", "text": "| Enrollment | 44 |",
    }
    retriever = _FieldEvidenceRetriever([enrollment])

    context = field_aware_context(
        retriever, "What score change does Cedar Trial B report?", [2], [score, enrollment]
    )

    assert [(row["chunk_id"], row["text"]) for row in context] == [(score["chunk_id"], score["text"])]
    assert retriever.lookups == [("Score Change", (2,))]


def test_enrollment_paraphrase_expands_only_requested_entities_in_scope():
    cedar = {
        "document_id": 2, "page_number": 1, "chunk_id": "cedar-enrollment",
        "source_type": "table", "text": "| Enrollment | 44 |",
    }
    birch = {
        "document_id": 3, "page_number": 1, "chunk_id": "birch-enrollment",
        "source_type": "table", "text": "| Enrollment | 44 |",
    }
    out_of_scope = {
        "document_id": 1, "page_number": 1, "chunk_id": "other-enrollment",
        "source_type": "table", "text": "| Enrollment | 40 |",
    }
    retriever = _FieldEvidenceRetriever([cedar, birch, out_of_scope])

    context = field_aware_context(
        retriever,
        "What enrollment count does each of Cedar Trial B and Birch Trial report?",
        [2, 3],
        [],
    )

    assert [(row["chunk_id"], row["text"]) for row in context] == [
        (cedar["chunk_id"], cedar["text"]), (birch["chunk_id"], birch["text"])
    ]
    assert retriever.lookups == [("Enrollment", (2,)), ("Enrollment", (3,))]


def test_missing_field_or_missing_entity_does_not_fill_from_unrelated_context():
    unrelated = {
        "document_id": 2, "page_number": 1, "chunk_id": "unrelated",
        "source_type": "table", "text": "| Enrollment | 44 |",
    }
    retriever = _FieldEvidenceRetriever([unrelated])

    assert field_aware_context(
        retriever, "Which biomarker was measured in Cedar Trial B?", [2], [unrelated]
    ) == []
    assert field_aware_context(
        retriever, "How many participants are listed for Cedar Trial C?", [], [unrelated]
    ) == []
    assert retriever.lookups == []


def test_multi_field_question_retains_evidence_from_both_pages():
    enrollment = {
        "document_id": 4, "page_number": 1, "chunk_id": "maple-enrollment",
        "source_type": "text", "text": "The Maple Trial enrolled 29 participants.",
    }
    score = {
        "document_id": 4, "page_number": 2, "chunk_id": "maple-score",
        "source_type": "text", "text": "Reported score change: +2 points",
    }
    retriever = _FieldEvidenceRetriever([])

    context = field_aware_context(
        retriever,
        "What enrollment and score change are reported for Maple Trial?",
        [4],
        [enrollment, score],
    )

    assert [(row["chunk_id"], row["text"]) for row in context] == [
        (enrollment["chunk_id"], enrollment["text"]), (score["chunk_id"], score["text"])
    ]
    assert retriever.lookups == [
        ("Enrollment", (4,)), ("Score Change", (4,))
    ]


def test_generalized_resolver_maps_only_labeled_field_aliases():
    examples = {
        "What is the Cobalt Project start date?": ("Start Date",),
        "When did the Silver Project begin?": ("Start Date",),
        "How long is the Silver Project scheduled to run?": ("Duration",),
        "What total allocation is listed for Cobalt Project?": ("Budget",),
        "Compare the per-item prices in Cobalt and Silver Projects.": ("Unit Price",),
        "Convert the Rose Parcel site size to acres.": ("Land Area",),
        "Which units are supported for land area in Amber Parcel?": ("Area Units",),
        "What performance threshold did Copper validation report?": ("Performance Threshold",),
        "What percentage of checks passed in Copper validation?": ("Pass Rate",),
        "What completion rate did Lilac validation report?": ("Completion Rate",),
        "How many days was the Copper validation measurement period?": ("Measurement Period",),
        "What median response time was measured by Copper validation?": ("Response Time",),
        "What throughput was observed in Copper validation?": ("Throughput",),
        "How can owners and brokers submit listings in the Slate guide?": ("Submission Method",),
    }
    assert all(requested_fields(question) == fields for question, fields in examples.items())


def test_ambiguous_or_invalid_field_aliases_do_not_expand():
    ambiguous = (
        "What price did the Cobalt Project report?",
        "Which unit did the Amber Parcel report?",
        "What rate did Copper validation report?",
        "What measurement was reported for Copper validation?",
        "What price threshold did Copper validation report?",
        "What footprint score did Rose Parcel report?",
    )
    assert all(requested_fields(question) == () for question in ambiguous)

    retriever = _FieldEvidenceRetriever([{
        "document_id": 1, "page_number": 1, "chunk_id": "decoy",
        "source_type": "table", "text": "| Budget | $2.4 million |",
    }])
    for question in ambiguous:
        assert field_aware_context(retriever, question, [1], retriever.rows) == []
    assert retriever.lookups == []


def test_filter_excerpt_keeps_budget_separate_from_date_and_duration_on_one_page():
    combined = {
        "document_id": 1, "page_number": 1, "chunk_id": "cobalt-page-1",
        "source_type": "text",
        "text": "Start date: 2025-02-10\nDuration: 18 months\nBudget: $2.4 million",
    }
    context = field_aware_context(
        _FieldEvidenceRetriever([]),
        "What total allocation is listed for Cobalt Project?",
        [1],
        [combined],
    )
    assert len(context) == 1
    assert context[0]["text"] == "Budget: $2.4 million"


def test_multiple_field_rows_with_identical_percentages_remain_distinct():
    table = {
        "document_id": 5, "page_number": 1, "chunk_id": "copper-metrics",
        "source_type": "table",
        "text": (
            "| Performance threshold | 80 percent |\n"
            "| Pass rate | 80 percent |\n"
            "| Completion rate | 82 percent |"
        ),
    }
    context = field_aware_context(
        _FieldEvidenceRetriever([]),
        "What performance threshold and pass rate did Copper validation report?",
        [5],
        [table],
    )
    assert len(context) == 1
    assert "| Performance threshold | 80 percent |" in context[0]["text"]
    assert "| Pass rate | 80 percent |" in context[0]["text"]
    assert "| Completion rate | 82 percent |" not in context[0]["text"]


def test_generalization_labels_are_independent_and_match_marked_source_pages():
    import fitz

    validate_ground_truth(FIELD_LABELS, require_sources=True)
    assert len(FIELD_LABELS["documents"]) == 7
    assert len(FIELD_LABELS["qa_pairs"]) == 28
    for qa in FIELD_LABELS["qa_pairs"]:
        for evidence in qa["expected_evidence"]:
            source = ROOT / "evaluation" / "datasets" / evidence["document_key"]
            with fitz.open(source) as pdf:
                page_text = " ".join(pdf[evidence["page_number"] - 1].get_text().split())
            passage = evidence["passage"]
            if "|" in passage:
                cells = [cell.strip() for cell in passage.strip("|").split("|")]
                assert all(cell.casefold() in page_text.casefold() for cell in cells if cell)
            else:
                assert passage.casefold() in page_text.casefold()


def test_additional_labels_merge_in_memory_without_mutating_either_source_set():
    from evaluation.compare_retrieval_strategies import merge_ground_truth_sets

    original = load_json(ROOT / "evaluation" / "ground_truth.rag-paraphrases.json")
    supplemental = load_json(ROOT / "evaluation" / "ground_truth.field-aware-generalization.json")
    merged = merge_ground_truth_sets([original, supplemental])

    assert (len(original["documents"]), len(original["qa_pairs"])) == (4, 19)
    assert (len(supplemental["documents"]), len(supplemental["qa_pairs"])) == (7, 28)
    assert (len(merged["documents"]), len(merged["qa_pairs"])) == (11, 47)
