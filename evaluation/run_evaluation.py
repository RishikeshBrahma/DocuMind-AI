"""Deterministic evaluation against manually labeled ground truth.

This tool compares prediction JSON with labels. It never calls the app, a model,
or a network service. Missing prediction files are reported as unavailable.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_GROUND_TRUTH = PROJECT_ROOT / "evaluation" / "ground_truth.json"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def validate_ground_truth(data: dict, *, require_sources: bool = False) -> None:
    """Validate label structure and, for CLI runs, fixture paths."""
    if not isinstance(data, dict) or not isinstance(data.get("version"), str):
        raise ValueError("Ground truth must be an object with a string 'version'.")
    for collection in ("documents", "qa_pairs", "conflict_cases"):
        if not isinstance(data.get(collection), list):
            raise ValueError(f"Ground truth '{collection}' must be an array.")
    documents = {}
    for doc in data["documents"]:
        if not isinstance(doc, dict) or not isinstance(doc.get("document_key"), str) or not doc["document_key"]:
            raise ValueError("Each document needs a non-empty document_key.")
        key = doc["document_key"]
        if key in documents:
            raise ValueError(f"Duplicate document_key: {key}")
        documents[key] = doc
        if not isinstance(doc.get("extraction_fields"), list):
            raise ValueError(f"Document {key} needs an extraction_fields array.")
        source = doc.get("source_pdf")
        if require_sources and not isinstance(source, str):
            raise ValueError(f"Document {key} needs source_pdf for benchmark validation.")
        if source is not None:
            source_path = Path(source)
            if source_path.is_absolute() or ".." in source_path.parts:
                raise ValueError(f"source_pdf must be a relative path inside evaluation/: {source}")
            resolved = (PROJECT_ROOT / "evaluation" / source_path).resolve()
            if PROJECT_ROOT.joinpath("evaluation").resolve() not in resolved.parents:
                raise ValueError(f"source_pdf must stay inside evaluation/: {source}")
            if require_sources and not resolved.is_file():
                raise ValueError(f"Benchmark source PDF does not exist: {source}")
        seen_fields = set()
        for field in doc["extraction_fields"]:
            if not isinstance(field, dict) or not isinstance(field.get("field"), str) or "expected_value" not in field:
                raise ValueError(f"Document {key} has a malformed extraction field label.")
            if field["field"] in seen_fields:
                raise ValueError(f"Document {key} repeats field {field['field']}.")
            seen_fields.add(field["field"])
            page = field.get("page_number")
            if page is not None and (type(page) is not int or page < 1):
                raise ValueError(f"Invalid page_number for {key}/{field['field']}.")
            if field["expected_value"] is not None and page is None:
                raise ValueError(f"Supported field {key}/{field['field']} needs a source page.")
    for qa in data["qa_pairs"]:
        if not isinstance(qa, dict) or not isinstance(qa.get("id"), str) or not qa["id"]:
            raise ValueError("Each QA pair needs a non-empty id.")
        if not isinstance(qa.get("document_keys"), list) or any(k not in documents for k in qa["document_keys"]):
            raise ValueError(f"QA pair {qa['id']} references an unknown document.")
        if not isinstance(qa.get("question"), str) or not isinstance(qa.get("expected_answer"), str):
            raise ValueError(f"QA pair {qa['id']} needs question and expected_answer strings.")
        if not isinstance(qa.get("expected_evidence"), list):
            raise ValueError(f"QA pair {qa['id']} expected_evidence must be an array.")
        for item in qa["expected_evidence"]:
            _validate_reference(item, documents, f"QA pair {qa['id']}")
            if not isinstance(item.get("passage"), str) or not item["passage"].strip():
                raise ValueError(f"QA pair {qa['id']} evidence needs a passage.")
    for case in data["conflict_cases"]:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"]:
            raise ValueError("Each conflict case needs a non-empty id.")
        if type(case.get("expected_conflict")) is not bool or not isinstance(case.get("claims"), list) or len(case["claims"]) < 2:
            raise ValueError(f"Conflict case {case['id']} needs a boolean label and at least two claims.")
        for claim in case["claims"]:
            _validate_reference(claim, documents, f"Conflict case {case['id']}")
            if "value" not in claim or not isinstance(claim.get("evidence"), str):
                raise ValueError(f"Conflict case {case['id']} claim needs value and evidence.")


def _validate_reference(item: dict, documents: dict, context: str) -> None:
    if not isinstance(item, dict) or item.get("document_key") not in documents:
        raise ValueError(f"{context} references an unknown document.")
    page = item.get("page_number")
    if type(page) is not int or page < 1:
        raise ValueError(f"{context} has an invalid page_number.")


def validate_predictions(predictions: dict) -> None:
    if not isinstance(predictions, dict):
        raise ValueError("Predictions must be a JSON object.")
    for name in ("extractions", "provenance", "retrieval", "qa_evidence", "answers", "citations", "conflicts"):
        if name in predictions and not isinstance(predictions[name], dict):
            raise ValueError(f"Predictions '{name}' must be an object.")
    for name in ("extractions", "provenance"):
        for key, fields in predictions.get(name, {}).items():
            if not isinstance(fields, dict):
                raise ValueError(f"Prediction {name}/{key} must be an object.")
            if name == "provenance" and any(
                not isinstance(value, dict) or ("page_number" in value and value["page_number"] is not None
                                                   and type(value["page_number"]) is not int)
                for value in fields.values()
            ):
                raise ValueError(f"Prediction provenance/{key} has a malformed page reference.")
    for name in ("retrieval", "qa_evidence", "citations"):
        for key, rows in predictions.get(name, {}).items():
            if not isinstance(rows, list):
                # Preserve per-query output so its malformed shape is counted
                # as invalid rather than aborting otherwise useful metrics.
                continue
            for row in rows:
                valid_page = (isinstance(row, dict)
                              and isinstance(row.get("document_key"), str)
                              and type(row.get("page_number")) is int
                              and row.get("page_number") >= 1)
                valid_rank = (not isinstance(row, dict) or "rank" not in row
                              or (type(row.get("rank")) is int and row["rank"] >= 1))
                valid_evidence = (not isinstance(row, dict)
                                  or ("evidence_text" not in row
                                      or isinstance(row.get("evidence_text"), str)))
                valid_source_type = (not isinstance(row, dict)
                                     or ("source_type" not in row
                                         or isinstance(row.get("source_type"), str)))
                # A malformed retrieval row is excluded from recall and counted
                # separately. Citation rows remain strict because citations are
                # asserted application outputs rather than ranked search results.
                if name in {"retrieval", "qa_evidence", "citations"} and not (
                    valid_page and valid_rank and valid_evidence and valid_source_type
                ):
                    continue
                if not valid_page or not valid_rank or not valid_evidence or not valid_source_type:
                    raise ValueError(f"Prediction {name}/{key} has a malformed document/page reference.")
    for key, value in predictions.get("conflicts", {}).items():
        if type(value) is not bool:
            raise ValueError(f"Prediction conflict {key} must be true or false.")
    statuses = predictions.get("component_status", {})
    if not isinstance(statuses, dict):
        raise ValueError("Predictions 'component_status' must be an object.")
    for name, status in statuses.items():
        if not isinstance(status, dict) or type(status.get("available")) is not bool:
            raise ValueError(f"Prediction component_status/{name} needs a boolean available field.")
        if not status["available"] and not isinstance(status.get("reason"), str):
            raise ValueError(f"Unavailable prediction component {name} needs a reason.")


def _canonical(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in sorted(value.items())}
    return value


def _valid_evidence_reference(row: Any) -> bool:
    return (
        isinstance(row, dict)
        and isinstance(row.get("document_key"), str)
        and type(row.get("page_number")) is int
        and row["page_number"] >= 1
        and ("rank" not in row or (type(row.get("rank")) is int and row["rank"] >= 1))
    )


def _invalid_evidence_row(row: Any) -> bool:
    return (
        not _valid_evidence_reference(row)
        or ("evidence_text" in row and not isinstance(row.get("evidence_text"), str))
        or ("source_type" in row and not isinstance(row.get("source_type"), str))
    )


def _valid_evidence_metadata(row: Any, *, ranked: bool) -> bool:
    """Check fields needed to trace an evidence row through the QA pipeline."""
    if not _valid_evidence_reference(row):
        return False
    if row.get("source_type") not in {"text", "table"}:
        return False
    if not isinstance(row.get("chunk_id"), str) or not row["chunk_id"].strip():
        return False
    if not ranked:
        return True
    score = row.get("score")
    return (
        type(row.get("rank")) is int and row["rank"] >= 1
        and isinstance(score, (int, float)) and not isinstance(score, bool)
        and math.isfinite(score)
    )


def _is_table_evidence(passage: str) -> bool:
    """Recognize explicit markdown table-cell labels in the current benchmark."""
    return passage.count("|") >= 2


def _matches_evidence(row: Any, expected: dict, *, require_table: bool = False) -> bool:
    if not _valid_evidence_reference(row):
        return False
    if (row["document_key"], row["page_number"]) != (
        expected["document_key"], expected["page_number"]
    ):
        return False
    if require_table and row.get("source_type") != "table":
        return False
    evidence_text = row.get("evidence_text")
    if not isinstance(evidence_text, str):
        return False
    return _canonical(expected["passage"]) in _canonical(evidence_text)


def _metric(numerator: int | None, denominator: int | None, definition: str,
            *, available: bool = True, missing_predictions: int = 0,
            incorrect_predictions: int = 0, invalid_predictions: int = 0,
            reason: str | None = None) -> dict:
    measured = available and denominator is not None and denominator > 0
    return {
        "numerator": numerator if available else None,
        "denominator": denominator,
        "value": numerator / denominator if measured and numerator is not None else None,
        "status": "measured" if measured else "unavailable",
        "definition": definition,
        "missing_predictions": missing_predictions,
        "incorrect_predictions": incorrect_predictions,
        "invalid_predictions": invalid_predictions,
        **({"reason": reason} if reason else {}),
    }


def evaluate(ground_truth: dict, predictions: dict | None = None, k: int = 5) -> dict:
    """Calculate metrics. Absent outputs are tallied separately from wrong ones."""
    if k < 1:
        raise ValueError("k must be at least 1")
    validate_ground_truth(ground_truth)
    has_predictions = predictions is not None
    if has_predictions:
        validate_predictions(predictions)
    predictions = predictions or {}
    extraction_predictions = predictions.get("extractions", {})
    provenance_predictions = predictions.get("provenance", {})
    retrieval_predictions = predictions.get("retrieval", {})
    answer_predictions = predictions.get("answers", {})
    citation_predictions = predictions.get("citations", {})
    conflict_predictions = predictions.get("conflicts", {})
    component_status = predictions.get("component_status", {})

    def component_available(name: str) -> bool:
        if name == "answers" and name not in component_status:
            # Backward-compatible prediction files predate the answer metric.
            # An absent answer block means that QA generation was not run.
            return has_predictions and "answers" in predictions
        return has_predictions and component_status.get(name, {}).get("available", True)

    def component_reason(name: str) -> str | None:
        if not has_predictions:
            return "prediction file not supplied"
        if name == "answers" and name not in component_status and "answers" not in predictions:
            return "answer predictions not supplied"
        return component_status.get(name, {}).get("reason")

    field_correct = field_total = field_missing = field_wrong = 0
    missing_correct = missing_total = missing_missing = missing_wrong = 0
    provenance_correct = provenance_total = provenance_missing = provenance_wrong = 0
    for document in ground_truth["documents"]:
        key = document["document_key"]
        for item in document["extraction_fields"]:
            field = item["field"]
            field_total += 1
            doc_predictions = extraction_predictions.get(key, {})
            if field not in doc_predictions:
                field_missing += 1
            elif _canonical(doc_predictions[field]) == _canonical(item["expected_value"]):
                field_correct += 1
            else:
                field_wrong += 1
            if item["expected_value"] is None:
                missing_total += 1
                if field not in doc_predictions:
                    missing_missing += 1
                elif doc_predictions[field] is None:
                    missing_correct += 1
                else:
                    missing_wrong += 1
            if item["expected_value"] is not None and item.get("page_number") is not None:
                provenance_total += 1
                field_provenance = provenance_predictions.get(key, {}).get(field)
                if not isinstance(field_provenance, dict) or "page_number" not in field_provenance:
                    provenance_missing += 1
                elif field_provenance["page_number"] == item["page_number"]:
                    provenance_correct += 1
                else:
                    provenance_wrong += 1

    answer_correct = answer_total = answer_missing = answer_wrong = answer_invalid = 0
    relevant_pages = retrieved_page_hits = retrieval_missing = retrieval_wrong = retrieval_invalid = 0
    retrieval_evidence_total = retrieval_evidence_hits = 0
    retrieval_evidence_missing = retrieval_evidence_wrong = retrieval_evidence_invalid = 0
    retrieval_table_total = retrieval_table_hits = 0
    retrieval_table_missing = retrieval_table_wrong = retrieval_table_invalid = 0
    qa_context_evidence_total = qa_context_evidence_hits = 0
    qa_context_evidence_missing = qa_context_evidence_wrong = qa_context_evidence_invalid = 0
    qa_context_table_total = qa_context_table_hits = 0
    qa_context_table_missing = qa_context_table_wrong = qa_context_table_invalid = 0
    citation_total = citation_correct = citation_missing = citation_wrong = 0
    citation_invalid = citation_recall_hits = citation_recall_total = citation_recall_wrong = 0
    retrieval_metadata_total = retrieval_metadata_valid = retrieval_metadata_invalid = 0
    qa_context_metadata_total = qa_context_metadata_valid = qa_context_metadata_invalid = 0
    retrieval_scope_total = retrieval_scope_violations = 0
    qa_context_scope_total = qa_context_scope_violations = 0
    for qa in ground_truth["qa_pairs"]:
        qa_id = qa["id"]
        answer_total += 1
        if qa_id not in answer_predictions:
            answer_missing += 1
        elif not isinstance(answer_predictions[qa_id], str) or not answer_predictions[qa_id].strip():
            answer_invalid += 1
        elif _canonical(answer_predictions[qa_id]) == _canonical(qa["expected_answer"]):
            answer_correct += 1
        else:
            answer_wrong += 1

        expected_pages = {(item["document_key"], item["page_number"])
                          for item in qa["expected_evidence"]}
        expected_evidence = qa["expected_evidence"]
        expected_table_evidence = [
            item for item in expected_evidence if _is_table_evidence(item["passage"])
        ]
        retrieval_evidence_total += len(expected_evidence)
        retrieval_table_total += len(expected_table_evidence)
        qa_context_evidence_total += len(expected_evidence)
        qa_context_table_total += len(expected_table_evidence)
        relevant_pages += len(expected_pages)
        citation_recall_total += len(expected_pages)
        raw_retrieval_rows = retrieval_predictions.get(qa_id, [])
        if qa_id in retrieval_predictions and not isinstance(raw_retrieval_rows, list):
            retrieval_invalid += 1
            retrieval_metadata_total += 1
            retrieval_metadata_invalid += 1
            raw_retrieval_rows = []
        for row in raw_retrieval_rows:
            retrieval_metadata_total += 1
            if _valid_evidence_metadata(row, ranked=True):
                retrieval_metadata_valid += 1
            else:
                retrieval_metadata_invalid += 1
            retrieval_scope_total += 1
            if isinstance(row, dict) and isinstance(row.get("document_key"), str):
                if row["document_key"] not in qa["document_keys"]:
                    retrieval_scope_violations += 1
            if (not isinstance(row, dict)
                    or not isinstance(row.get("document_key"), str)
                    or type(row.get("page_number")) is not int
                    or row["page_number"] < 1
                    or ("rank" in row and (type(row["rank"]) is not int or row["rank"] < 1))):
                retrieval_invalid += 1
            if _invalid_evidence_row(row):
                retrieval_evidence_invalid += 1
                if isinstance(row, dict) and row.get("source_type") == "table":
                    retrieval_table_invalid += 1
        if qa_id not in retrieval_predictions:
            retrieval_missing += len(expected_pages)
            retrieval_evidence_missing += len(expected_evidence)
            retrieval_table_missing += len(expected_table_evidence)
        else:
            valid_rows = [item for item in retrieval_predictions[qa_id]
                          if isinstance(item, dict)
                          and isinstance(item.get("document_key"), str)
                          and type(item.get("page_number")) is int
                          and item["page_number"] >= 1
                          and ("rank" not in item
                               or (type(item.get("rank")) is int and item["rank"] >= 1))]
            retrieved_pages = {(item["document_key"], item["page_number"])
                               for item in valid_rows[:k]}
            retrieved_page_hits += len(expected_pages & retrieved_pages)
            retrieval_wrong += len(expected_pages - retrieved_pages)
            top_rows = valid_rows[:k]
            for expected in expected_evidence:
                if any(_matches_evidence(row, expected) for row in top_rows):
                    retrieval_evidence_hits += 1
                else:
                    retrieval_evidence_wrong += 1
            for expected in expected_table_evidence:
                if any(_matches_evidence(row, expected, require_table=True) for row in top_rows):
                    retrieval_table_hits += 1
                else:
                    retrieval_table_wrong += 1

        qa_evidence_predictions = predictions.get("qa_evidence", {})
        if "qa_evidence" in predictions:
            if qa_id not in qa_evidence_predictions:
                qa_context_evidence_missing += len(expected_evidence)
                qa_context_table_missing += len(expected_table_evidence)
            else:
                context_rows = qa_evidence_predictions[qa_id]
                if not isinstance(context_rows, list):
                    qa_context_metadata_total += 1
                    qa_context_metadata_invalid += 1
                    qa_context_scope_total += 1
                    qa_context_evidence_invalid += 1
                    qa_context_table_invalid += 1
                    qa_context_evidence_wrong += len(expected_evidence)
                    qa_context_table_wrong += len(expected_table_evidence)
                else:
                    for row in context_rows:
                        qa_context_metadata_total += 1
                        if _valid_evidence_metadata(row, ranked=False):
                            qa_context_metadata_valid += 1
                        else:
                            qa_context_metadata_invalid += 1
                        qa_context_scope_total += 1
                        if isinstance(row, dict) and isinstance(row.get("document_key"), str):
                            if row["document_key"] not in qa["document_keys"]:
                                qa_context_scope_violations += 1
                        if _invalid_evidence_row(row):
                            qa_context_evidence_invalid += 1
                            if isinstance(row, dict) and row.get("source_type") == "table":
                                qa_context_table_invalid += 1
                    for expected in expected_evidence:
                        if any(_matches_evidence(row, expected) for row in context_rows):
                            qa_context_evidence_hits += 1
                        else:
                            qa_context_evidence_wrong += 1
                    for expected in expected_table_evidence:
                        if any(_matches_evidence(row, expected, require_table=True) for row in context_rows):
                            qa_context_table_hits += 1
                        else:
                            qa_context_table_wrong += 1
        if qa_id not in citation_predictions:
            citation_missing += len(expected_pages)
            continue
        citations = citation_predictions[qa_id]
        if not isinstance(citations, list):
            citation_invalid += 1
            citation_recall_wrong += len(expected_pages)
            continue
        valid_citations = []
        for citation in citations:
            if (not isinstance(citation, dict)
                    or not isinstance(citation.get("document_key"), str)
                    or type(citation.get("page_number")) is not int
                    or citation["page_number"] < 1
                    or ("rank" in citation and
                        (type(citation["rank"]) is not int or citation["rank"] < 1))):
                citation_invalid += 1
                continue
            valid_citations.append(citation)
        cited_pages = {(item["document_key"], item["page_number"])
                       for item in valid_citations}
        citation_recall_hits += len(expected_pages & cited_pages)
        citation_recall_wrong += len(expected_pages - cited_pages)
        for citation in valid_citations:
            citation_total += 1
            if (citation["document_key"], citation["page_number"]) in expected_pages:
                citation_correct += 1
            else:
                citation_wrong += 1

    tp = fp = fn = 0
    conflict_missing = 0
    labeled = ground_truth["conflict_cases"]
    for case in labeled:
        case_id = case["id"]
        if case_id not in conflict_predictions:
            conflict_missing += 1
            continue
        expected = case["expected_conflict"]
        predicted = conflict_predictions[case_id]
        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and expected:
            fn += 1

    extraction_available = component_available("extractions")
    provenance_available = component_available("provenance")
    retrieval_available = component_available("retrieval")
    citation_available = component_available("citations")
    answer_available = component_available("answers")
    conflict_available = component_available("conflicts")
    retrieval_evidence_schema = predictions.get("retrieval_evidence_schema") == 1 or any(
        isinstance(row, dict) and isinstance(row.get("evidence_text"), str)
        for rows in retrieval_predictions.values() if isinstance(rows, list)
        for row in rows
    )
    retrieval_evidence_available = retrieval_available and retrieval_evidence_schema
    qa_context_available = retrieval_evidence_available and "qa_evidence" in predictions
    retrieval_evidence_reason = component_reason("retrieval") or (
        "retrieved chunk text is not included in the prediction file"
        if retrieval_available and not retrieval_evidence_schema else None
    )
    qa_context_reason = retrieval_evidence_reason or (
        "comparison-expanded QA evidence is not included in the prediction file"
        if retrieval_evidence_available and "qa_evidence" not in predictions else None
    )
    metrics = {
        "answer_exact_match": _metric(answer_correct, answer_total,
            "Exact answer equality after whitespace and case normalization; this is not semantic grading.",
            available=answer_available,
            missing_predictions=answer_missing if answer_available else 0,
            incorrect_predictions=answer_wrong if answer_available else 0,
            invalid_predictions=answer_invalid if answer_available else 0,
            reason=component_reason("answers")),
        "structured_field_accuracy": _metric(field_correct, field_total,
            "Exact normalized equality across labeled fields; absent field outputs count as missing, not incorrect values.",
            available=extraction_available, missing_predictions=field_missing if extraction_available else 0,
            incorrect_predictions=field_wrong if extraction_available else 0, reason=component_reason("extractions")),
        "missing_field_behavior": _metric(missing_correct, missing_total,
            "Expected-null fields explicitly predicted as null divided by labeled expected-null fields.",
            available=extraction_available, missing_predictions=missing_missing if extraction_available else 0,
            incorrect_predictions=missing_wrong if extraction_available else 0, reason=component_reason("extractions")),
        "retrieval_recall_at_k": _metric(retrieved_page_hits, relevant_pages,
            f"Distinct expected evidence (document_key, page_number) pairs in the first {k} retrieved results divided by labeled evidence pairs.",
            available=retrieval_available, missing_predictions=retrieval_missing if retrieval_available else 0,
            incorrect_predictions=retrieval_wrong if retrieval_available else 0,
            invalid_predictions=retrieval_invalid if retrieval_available else 0,
            reason=component_reason("retrieval")),
        "retrieval_evidence_recall_at_k": _metric(retrieval_evidence_hits, retrieval_evidence_total,
            f"Labeled evidence passages found verbatim in retrieved chunk text among the first {k} ranked results.",
            available=retrieval_evidence_available,
            missing_predictions=retrieval_evidence_missing if retrieval_evidence_available else 0,
            incorrect_predictions=retrieval_evidence_wrong if retrieval_evidence_available else 0,
            invalid_predictions=retrieval_evidence_invalid if retrieval_evidence_available else 0,
            reason=retrieval_evidence_reason),
        "retrieval_table_evidence_recall_at_k": _metric(retrieval_table_hits, retrieval_table_total,
            f"Labeled markdown-table evidence passages found in source_type=table chunks among the first {k} ranked results.",
            available=retrieval_evidence_available,
            missing_predictions=retrieval_table_missing if retrieval_evidence_available else 0,
            incorrect_predictions=retrieval_table_wrong if retrieval_evidence_available else 0,
            invalid_predictions=retrieval_table_invalid if retrieval_evidence_available else 0,
            reason=retrieval_evidence_reason),
        "qa_context_evidence_recall": _metric(qa_context_evidence_hits, qa_context_evidence_total,
            "Labeled evidence passages present in the full evidence context assembled for QA, including targeted table expansion.",
            available=qa_context_available,
            missing_predictions=qa_context_evidence_missing if qa_context_available else 0,
            incorrect_predictions=qa_context_evidence_wrong if qa_context_available else 0,
            invalid_predictions=qa_context_evidence_invalid if qa_context_available else 0,
            reason=qa_context_reason),
        "qa_context_table_evidence_recall": _metric(qa_context_table_hits, qa_context_table_total,
            "Labeled markdown-table evidence passages present in source_type=table chunks in the full QA evidence context.",
            available=qa_context_available,
            missing_predictions=qa_context_table_missing if qa_context_available else 0,
            incorrect_predictions=qa_context_table_wrong if qa_context_available else 0,
            invalid_predictions=qa_context_table_invalid if qa_context_available else 0,
            reason=qa_context_reason),
        "retrieval_evidence_metadata_validity": _metric(
            retrieval_metadata_valid, retrieval_metadata_total,
            "Ranked evidence rows with valid document/page, source type, chunk ID, rank, and finite score metadata.",
            available=retrieval_available and "retrieval" in predictions,
            incorrect_predictions=retrieval_metadata_invalid,
            invalid_predictions=retrieval_metadata_invalid,
            reason=component_reason("retrieval")),
        "qa_context_evidence_metadata_validity": _metric(
            qa_context_metadata_valid, qa_context_metadata_total,
            "Expanded QA-context rows with valid document/page, source type, and chunk ID metadata; rank and score are not required after expansion.",
            available=qa_context_available,
            incorrect_predictions=qa_context_metadata_invalid,
            invalid_predictions=qa_context_metadata_invalid,
            reason=qa_context_reason),
        "retrieval_document_scope_violations": _metric(
            retrieval_scope_violations, retrieval_scope_total,
            "Ranked evidence rows whose document key is outside the question's selected document_keys; lower is better.",
            available=retrieval_available and "retrieval" in predictions,
            incorrect_predictions=retrieval_scope_violations,
            reason=component_reason("retrieval")),
        "qa_context_document_scope_violations": _metric(
            qa_context_scope_violations, qa_context_scope_total,
            "Expanded QA-context rows whose document key is outside the question's selected document_keys; lower is better.",
            available=qa_context_available,
            incorrect_predictions=qa_context_scope_violations,
            reason=qa_context_reason),
        "citation_page_correctness": _metric(citation_correct, citation_total,
            "Emitted citations matching a labeled evidence document and page divided by all emitted citations.",
            available=citation_available and citation_total > 0,
            missing_predictions=citation_missing if citation_available else 0,
            incorrect_predictions=citation_wrong if citation_available else 0,
            invalid_predictions=citation_invalid if citation_available else 0,
            reason=component_reason("citations") or ("no citations emitted" if not citation_total else None)),
        "citation_page_recall": _metric(citation_recall_hits, citation_recall_total,
            "Labeled evidence document/page pairs cited divided by all labeled evidence pairs.",
            available=citation_available, missing_predictions=citation_missing if citation_available else 0,
            incorrect_predictions=citation_recall_wrong if citation_available else 0,
            invalid_predictions=citation_invalid if citation_available else 0,
            reason=component_reason("citations")),
        "extraction_provenance_page_accuracy": _metric(provenance_correct, provenance_total,
            "Supported extracted fields with the exact labeled source page divided by supported fields with labeled pages.",
            available=provenance_available, missing_predictions=provenance_missing if provenance_available else 0,
            incorrect_predictions=provenance_wrong if provenance_available else 0, reason=component_reason("provenance")),
        "conflict_precision": _metric(tp, tp + fp if has_predictions else None,
            "Detected labeled conflicts divided by explicitly predicted conflict cases.",
            available=conflict_available and tp + fp > 0,
            missing_predictions=conflict_missing if conflict_available else 0,
            incorrect_predictions=fp if conflict_available else 0,
            reason=component_reason("conflicts") or ("no conflict cases predicted" if tp + fp == 0 else None)),
        "conflict_recall": _metric(tp, tp + fn if conflict_available else len([c for c in labeled if c["expected_conflict"]]),
            "Detected labeled conflicts divided by labeled true conflicts; omitted case predictions are reported separately.",
            available=conflict_available and tp + fn > 0,
            missing_predictions=conflict_missing if conflict_available else 0,
            incorrect_predictions=fn if conflict_available else 0, reason=component_reason("conflicts")),
    }
    return {
        "ground_truth_version": ground_truth.get("version", "unknown"),
        "dataset_status": ground_truth.get("dataset_status", "unspecified"),
        "counts": {"documents": len(ground_truth["documents"]), "qa_pairs": len(ground_truth["qa_pairs"]),
                   "conflict_cases": len(labeled)},
        "metrics": metrics,
        "confusion_counts": {"true_positive": tp, "false_positive": fp, "false_negative": fn,
                             "missing_predictions": conflict_missing},
    }


def print_report(report: dict) -> None:
    print(f"Ground truth version: {report['ground_truth_version']}")
    print(f"Dataset status: {report['dataset_status']}")
    print("Counts: " + ", ".join(f"{name}={count}" for name, count in report["counts"].items()))
    for name, metric in report["metrics"].items():
        value = f"{metric['value']:.3f}" if metric["status"] == "measured" else "unavailable"
        print(f"{name}: {value} ({metric['numerator']}/{metric['denominator']}) [{metric['status']}]")
        if metric.get("reason"):
            print(f"  Reason: {metric['reason']}")
        print(f"  Missing predictions: {metric['missing_predictions']}; incorrect predictions: {metric['incorrect_predictions']}; invalid predictions: {metric.get('invalid_predictions', 0)}")
        print(f"  Definition: {metric['definition']}")
    print("Conflict counts: " + ", ".join(f"{name}={count}" for name, count in report["confusion_counts"].items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--predictions", type=Path, help="JSON file containing actual deterministic application outputs.")
    parser.add_argument("-k", type=int, default=5, help="Retrieval recall cutoff (default: 5).")
    parser.add_argument("--json-output", type=Path, help="Optional path to write the metric report JSON.")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")
    try:
        ground_truth = load_json(args.ground_truth)
        validate_ground_truth(ground_truth, require_sources=True)
        predictions = load_json(args.predictions) if args.predictions else None
        report = evaluate(ground_truth, predictions, k=args.k)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    print_report(report)
    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
