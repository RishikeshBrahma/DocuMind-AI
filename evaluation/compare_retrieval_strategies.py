"""Offline comparison of experimental field and entity retrieval strategies.

This module is evaluation-only. It does not alter the application Retriever and
uses only the explicitly synthetic PDFs referenced by the supplied labels.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from evaluation.generate_retrieval_predictions import (
    _document_id_to_filename,
    collect_retrieval_outputs,
    make_prediction_document,
)
from evaluation.run_evaluation import evaluate, load_json, validate_ground_truth


_ENROLLMENT_INTENT = re.compile(
    r"\b(enrollment|enrolment|enrolled|enroll|number of (?:participants|people|individuals)|"
    r"count of (?:participants|people|individuals)|how many (?:participants|people|individuals)|"
    r"(?:participants|people|individuals) (?:took part|participated|are listed|were listed))\b",
    re.IGNORECASE,
)
_COMPLETION_CONTEXT = re.compile(r"\b(complet(?:e|ed|ion)|follow[ -]?up|finish(?:ed)?)\b", re.IGNORECASE)
_SCORE_CHANGE_INTENT = re.compile(
    r"\b(?:score\s+(?:change|increase|decrease|gain|loss)|"
    r"change\s+in\s+(?:the\s+)?score|how\s+much\s+(?:did\s+)?(?:the\s+)?score\s+change)\b",
    re.IGNORECASE,
)
_FIELD_INTENTS = {
    "Enrollment": re.compile(
        r"\b(?:enrollment|enrolment|enrolled|enroll|number of (?:participants|people|individuals)|"
        r"count of (?:participants|people|individuals)|how many (?:participants|people|individuals)|"
        r"(?:participants|people|individuals) (?:took part|participated|are listed|were listed))\b",
        re.IGNORECASE,
    ),
    "Score Change": _SCORE_CHANGE_INTENT,
    "Start Date": re.compile(
        r"\b(?:start(?:ing)? date|date (?:began|started)|when did .{1,80}\b(?:begin|start))\b",
        re.IGNORECASE,
    ),
    "Duration": re.compile(
        r"\b(?:duration|project length|scheduled to run|how long .{1,80}\b(?:run|last|take))\b",
        re.IGNORECASE,
    ),
    "Budget": re.compile(
        r"\b(?:budgets?|total allocations?|funding allocations?|allocated funds)\b", re.IGNORECASE
    ),
    "Unit Price": re.compile(
        r"\b(?:unit prices?|costs? per unit|prices? per (?:unit|item)|per[ -]unit costs?|per[ -]item prices?)\b",
        re.IGNORECASE,
    ),
    "Land Area": re.compile(
        r"\b(?:land area|land areas|site size|parcel area|area of (?:the )?(?:parcel|site)|"
        r"convert .{0,80}\b(?:to|into) (?:acres?|hectares?))\b",
        re.IGNORECASE,
    ),
    "Area Units": re.compile(
        r"\b(?:area units?|units? (?:supported|used|available) for (?:land |site )?area|"
        r"(?:what|which) units? (?:are )?(?:supported|used|available) for (?:land |site )?area)\b",
        re.IGNORECASE,
    ),
    "Performance Threshold": re.compile(
        r"\b(?:performance thresholds?|validation thresholds?|minimum passing score|performance floor)\b",
        re.IGNORECASE,
    ),
    "Pass Rate": re.compile(
        r"\b(?:pass rate|what percentage of (?:checks|tests) passed|what percent of (?:checks|tests) passed)\b",
        re.IGNORECASE,
    ),
    "Completion Rate": re.compile(
        r"\b(?:completion rate|proportion completed|percentage completed)\b", re.IGNORECASE
    ),
    "Measurement Period": re.compile(
        r"\b(?:measurement period|observation period|how many days .{0,80}(?:measurement|observation|validation) period)\b",
        re.IGNORECASE,
    ),
    "Response Time": re.compile(
        r"\b(?:response time|latency|median response)\b", re.IGNORECASE
    ),
    "Throughput": re.compile(r"\bthroughput\b", re.IGNORECASE),
    "Submission Method": re.compile(
        r"\b(?:submission methods?|listing submission|how can .{0,80}submit listings?)\b",
        re.IGNORECASE,
    ),
}
_FIELD_SOURCE_PATTERNS = {
    "Enrollment": re.compile(r"\b(?:enrollment|enrolment|enrolled|participants?)\b", re.IGNORECASE),
    "Score Change": re.compile(r"\bscore\b.{0,50}\b(?:change|increased?|decreased?|gain|loss)\b|\b(?:change|increased?|decreased?|gain|loss)\b.{0,50}\bscore\b", re.IGNORECASE),
    "Start Date": re.compile(r"\b(?:start(?:ing)? date|began on|started on|launch date)\b", re.IGNORECASE),
    "Duration": re.compile(r"\b(?:duration|scheduled to run|runs? for|lasts? for|project length)\b", re.IGNORECASE),
    "Budget": re.compile(r"\b(?:budgets?|total allocations?|funding allocations?|allocated funds)\b", re.IGNORECASE),
    "Unit Price": re.compile(r"\b(?:unit prices?|costs? per unit|prices? per (?:unit|item)|per[ -]unit costs?|per[ -]item prices?)\b", re.IGNORECASE),
    "Land Area": re.compile(r"\b(?:land area|site size|parcel area)\b", re.IGNORECASE),
    "Area Units": re.compile(r"\b(?:supported )?(?:land[ -]area|area|site) units?\b", re.IGNORECASE),
    "Performance Threshold": re.compile(r"\b(?:performance thresholds?|validation thresholds?|minimum passing score|performance floor)\b", re.IGNORECASE),
    "Pass Rate": re.compile(r"\bpass rate\b", re.IGNORECASE),
    "Completion Rate": re.compile(r"\bcompletion rate\b", re.IGNORECASE),
    "Measurement Period": re.compile(r"\b(?:measurement period|observation period)\b", re.IGNORECASE),
    "Response Time": re.compile(r"\b(?:median )?response time|latency\b", re.IGNORECASE),
    "Throughput": re.compile(r"\bthroughput\b", re.IGNORECASE),
    "Submission Method": re.compile(r"\b(?:listing )?submission methods?\b", re.IGNORECASE),
}
_ENTITY_REFERENCE = re.compile(
    r"\b(?:trials?|projects?|parcels?|validations?|guides?|programs?|initiatives?)\b|\b(?:study|project|parcel|validation|guide)\s+id\s*:",
    re.IGNORECASE,
)


def enrollment_alias_query(question: str) -> str:
    """Add a canonical source-field term only for a conservative enrollment intent."""
    if _COMPLETION_CONTEXT.search(question) or not _ENROLLMENT_INTENT.search(question):
        return question
    if re.search(r"\benrollment|enrolment\b", question, re.IGNORECASE):
        return question
    return f"{question} enrollment enrolled participant count"


def _doc_titles(metadata: list[dict]) -> dict[int, list[str]]:
    titles: dict[int, list[str]] = {}
    for item in metadata:
        document_id = item.get("document_id")
        if type(document_id) is not int:
            continue
        text = item.get("text", "")
        if not isinstance(text, str):
            continue
        aliases = titles.setdefault(document_id, [])
        for line in text.splitlines():
            candidate = line.strip()
            match = re.match(
                r"^(?:Synthetic\s+)?(.+?\s+(?:Trial|Project|Parcel|Validation|Guide)(?:\s+[A-Z])?)$",
                candidate,
                re.IGNORECASE,
            )
            if match and match.group(1).strip() not in aliases:
                aliases.append(match.group(1).strip())
            entity = re.match(r"^Entity\s*:\s*(.+?)\s*$", candidate, re.IGNORECASE)
            if entity and entity.group(1).strip() not in aliases:
                aliases.append(entity.group(1).strip())
            study_id = re.match(r"^Study\s+ID\s*:\s*(\S+)", candidate, re.IGNORECASE)
            if study_id and study_id.group(1) not in aliases:
                aliases.append(study_id.group(1))
    return titles


def requested_documents(
    question: str, allowed_ids: list[int], titles: dict[int, str | list[str]]
) -> list[int]:
    """Select only explicitly named entity titles from the already-authorized scope."""
    folded = question.casefold()
    matches = {}
    for document_id in allowed_ids:
        aliases = titles.get(document_id, [])
        if isinstance(aliases, str):
            aliases = [aliases]
        matched_aliases = [alias for alias in aliases if alias.casefold() in folded]
        if matched_aliases:
            matches[document_id] = matched_aliases
    if not matches:
        return []
    # A shared parent alias (e.g. "Cedar Trial") must not add an unmentioned
    # sibling when the query names one subtype. If both sibling names appear,
    # keep both explicitly matched documents.
    specific_matches = {}
    for document_id, aliases in matches.items():
        specific_matches[document_id] = [
            alias for alias in aliases
            if not any(
                len(other_alias) > len(alias)
                and other_alias.casefold().startswith(alias.casefold() + " ")
                for other_alias in aliases
            )
        ]
    requested = []
    for document_id in allowed_ids:
        aliases = specific_matches.get(document_id, [])
        if not aliases:
            continue
        shadowed = any(
            len(other_alias) > len(alias)
            and other_alias.casefold().startswith(alias.casefold() + " ")
            for alias in aliases
            for other_id, other_aliases in specific_matches.items()
            if other_id != document_id
            for other_alias in other_aliases
        )
        if not shadowed:
            requested.append(document_id)
    return requested


def enrollment_intent(question: str) -> bool:
    return bool(_FIELD_INTENTS["Enrollment"].search(question)) and not bool(_COMPLETION_CONTEXT.search(question))


def requested_field(question: str) -> str | None:
    """Resolve only field intents supported by this offline experiment.

    Enrollment synonyms are deliberately conservative; completion questions are
    excluded. Score-change wording is kept distinct from other numerical fields.
    """
    fields = requested_fields(question)
    return fields[0] if len(fields) == 1 else None


def requested_fields(question: str) -> tuple[str, ...]:
    """Resolve only explicit, unambiguous field intents in the question."""
    fields = []
    for field, intent in _FIELD_INTENTS.items():
        if field == "Enrollment":
            if enrollment_intent(question):
                fields.append(field)
        elif intent.search(question):
            fields.append(field)
    if "Area Units" in fields and re.search(
        r"\bunits? (?:are )?(?:supported|used|available) for (?:land |site )?area\b",
        question,
        re.IGNORECASE,
    ):
        fields = [field for field in fields if field != "Land Area"]
    return tuple(fields)


def _matches_requested_field(field: str, row: dict) -> bool:
    text = row.get("text")
    if not isinstance(text, str):
        return False
    return field in _FIELD_SOURCE_PATTERNS and _FIELD_SOURCE_PATTERNS[field].search(text) is not None


def _field_excerpt(field: str, text: object) -> str | None:
    """Keep only lines/sentences that express one requested source field."""
    if not isinstance(text, str) or field not in _FIELD_SOURCE_PATTERNS:
        return None
    marker = _FIELD_SOURCE_PATTERNS[field]
    excerpts = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) >= 2 and marker.search(cells[0]):
            excerpts.append(stripped)
            continue
        key = re.match(r"^([^:]{2,70}):\s*(.+)$", stripped)
        if key and marker.search(key.group(1)):
            excerpts.append(stripped)
            continue
        # Split prose into clauses so two labeled facts on one page do not
        # carry each other's values into the experimental context.
        clauses = re.split(r"(?<=[.!?])\s+|;\s+|\s+and\s+", stripped)
        excerpts.extend(clause.strip() for clause in clauses if marker.search(clause))
    unique = list(dict.fromkeys(excerpts))
    return "\n".join(unique) if unique else None


def _filter_to_fields(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    filtered = []
    for row in rows:
        snippets = [_field_excerpt(field, row.get("text")) for field in fields]
        snippets = [snippet for snippet in snippets if snippet]
        if snippets:
            item = dict(row)
            item["text"] = "\n".join(dict.fromkeys("\n".join(snippets).splitlines()))
            item["evidence_excerpt"] = True
            filtered.append(item)
    return filtered


def _table_field_chunks(retriever, fields: tuple[str, ...], document_ids: list[int]) -> list[dict]:
    store = getattr(retriever, "vector_store", None)
    get_chunks = getattr(store, "get_chunks", None)
    if callable(get_chunks):
        return [
            chunk
            for document_id in document_ids
            for chunk in get_chunks(document_ids=[document_id], source_type="table")
        ]
    lookup = getattr(retriever, "retrieve_table_evidence", None)
    if callable(lookup):
        return [
            item
            for field in fields
            for document_id in document_ids
            for item in lookup(field, [document_id])
        ]
    return []


def field_aware_context(retriever, question: str, requested_ids: list[int], context: list[dict]) -> list[dict]:
    """Experimental expansion restricted to a resolved field and named docs."""
    fields = requested_fields(question)
    if not fields or not requested_ids:
        return []
    expanded = list(context)
    expanded.extend(_table_field_chunks(retriever, fields, requested_ids))
    return _dedupe(_filter_to_fields(expanded, fields))


def _row(result: dict, id_to_filename: dict[int, str], rank: int | None = None) -> dict:
    output = {
        "document_key": id_to_filename[result["document_id"]],
        "page_number": result["page_number"],
        "chunk_id": result.get("chunk_id"),
        "source_type": result.get("source_type"),
    }
    if rank is not None:
        output["rank"] = rank
    if "score" in result:
        output["score"] = result["score"]
    if isinstance(result.get("text"), str):
        output["evidence_text"] = result["text"]
    return output


def _dedupe(rows: list[dict]) -> list[dict]:
    seen = set()
    output = []
    for item in rows:
        key = (item.get("document_id"), item.get("page_number"), item.get("chunk_id"))
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output


def _field_resolution_summary(labels: dict, diagnostics: dict[str, dict]) -> dict:
    """Score annotations after strategy execution; labels never direct retrieval."""
    annotated = [qa for qa in labels["qa_pairs"] if isinstance(qa.get("field_targets"), list)]
    expected = sum(len(qa["field_targets"]) for qa in annotated)
    predicted = sum(len(diagnostics[qa["id"]]["requested_fields"]) for qa in annotated)
    correct = sum(diagnostics[qa["id"]]["correct_field_mappings"] or 0 for qa in annotated)
    incorrect = sum(diagnostics[qa["id"]]["incorrect_field_mappings"] or 0 for qa in annotated)
    missed = sum(diagnostics[qa["id"]]["missed_field_mappings"] or 0 for qa in annotated)
    by_status = {}
    for qa in annotated:
        status = qa.get("field_resolution_status", "unspecified")
        item = by_status.setdefault(status, {"queries": 0, "incorrect_mappings": 0, "false_triggers": 0})
        item["queries"] += 1
        item["incorrect_mappings"] += diagnostics[qa["id"]]["incorrect_field_mappings"] or 0
        item["false_triggers"] += bool(diagnostics[qa["id"]]["requested_fields"]) and status in {
            "ambiguous", "invalid_alias", "missing_field"
        }
    return {
        "annotated_queries": len(annotated),
        "expected_field_mappings": expected,
        "predicted_field_mappings": predicted,
        "correct_field_mappings": {"numerator": correct, "denominator": expected},
        "incorrect_field_mappings": {"numerator": incorrect, "denominator": predicted},
        "missed_valid_field_mappings": {"numerator": missed, "denominator": expected},
        "mapping_precision": {"numerator": correct, "denominator": predicted},
        "mapping_recall": {"numerator": correct, "denominator": expected},
        "unresolved_cases_without_field_mapping": {
            "numerator": sum(
                not diagnostics[qa["id"]]["requested_fields"]
                for qa in annotated
                if qa.get("field_resolution_status") in {"ambiguous", "invalid_alias", "missing_field"}
            ),
            "denominator": sum(
                qa.get("field_resolution_status") in {"ambiguous", "invalid_alias", "missing_field"}
                for qa in annotated
            ),
        },
        "by_resolution_status": by_status,
    }


def merge_ground_truth_sets(label_sets: list[dict]) -> dict:
    """Combine distinct independently labeled files without rewriting either."""
    merged = {"version": "1.0", "description": "; ".join(
        item.get("description", "") for item in label_sets if item.get("description")
    ), "documents": [], "qa_pairs": [], "conflict_cases": []}
    seen = {key: set() for key in ("documents", "qa_pairs", "conflict_cases")}
    for labels in label_sets:
        validate_ground_truth(labels)
        for collection, key in (("documents", "document_key"), ("qa_pairs", "id"), ("conflict_cases", "id")):
            for item in labels.get(collection, []):
                identifier = item.get(key)
                if identifier in seen[collection]:
                    raise ValueError(f"Duplicate {collection[:-1]} identifier across ground-truth files: {identifier}")
                seen[collection].add(identifier)
                merged[collection].append(item)
    validate_ground_truth(merged)
    return merged


def compare_strategies(labels: dict, retriever, metadata: list[dict], k: int = 5) -> dict:
    """Run baseline and evaluation-only alias/entity/field strategies."""
    from app.rag.retriever import expand_comparison_table_evidence

    id_to_filename = _document_id_to_filename(metadata)
    filename_to_id = {name: key for key, name in id_to_filename.items()}
    titles = _doc_titles(metadata)
    _, baseline_context = collect_retrieval_outputs(labels, retriever, metadata, top_k=k)
    strategy_data = {}
    query_diagnostics = {}

    all_ids = list(id_to_filename)
    for strategy in ("baseline", "field_alias", "entity_aware", "combined", "entity_field_aware"):
        retrieval_by_id: dict[str, list[dict]] = {}
        context_by_id: dict[str, list[dict]] = {}
        query_diagnostics[strategy] = {}
        for qa in labels["qa_pairs"]:
            allowed_ids = [filename_to_id[key] for key in qa["document_keys"]]
            alias_on = strategy in {"field_alias", "combined"} and enrollment_intent(qa["question"])
            query = enrollment_alias_query(qa["question"]) if alias_on else qa["question"]
            requested = requested_documents(qa["question"], allowed_ids, titles)
            globally_requested = requested_documents(qa["question"], all_ids, titles)
            scoped_ids = (
                requested
                if strategy in {"entity_aware", "combined", "entity_field_aware"} and requested
                else allowed_ids
            )
            if strategy == "entity_field_aware" and (
                (globally_requested or _ENTITY_REFERENCE.search(qa["question"])) and not requested
            ):
                # An explicitly named but unauthorized entity is unresolved in
                # this experiment; never substitute a similar in-scope entity.
                scoped_ids = []
            started = time.perf_counter()
            ranked = retriever.retrieve(query=query, top_k=k, document_ids=scoped_ids)
            context = expand_comparison_table_evidence(retriever, qa["question"], ranked)
            if strategy in {"entity_aware", "combined", "entity_field_aware"} and enrollment_intent(qa["question"]):
                # Experimental entity-scoped row lookup: each named entity must
                # independently match Enrollment and remain in user scope.
                for document_id in requested:
                    context.extend(retriever.retrieve_table_evidence("Enrollment", [document_id]))
            if strategy == "entity_field_aware":
                # The field resolver maps justified aliases to a source field;
                # lookup remains restricted to explicitly requested documents.
                context = field_aware_context(retriever, qa["question"], requested, context)
            context = _dedupe(context)
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            retrieval_by_id[qa["id"]] = [
                _row(item, id_to_filename, rank) for rank, item in enumerate(ranked, 1)
            ]
            context_by_id[qa["id"]] = [_row(item, id_to_filename) for item in context]
            baseline_ids = {
                row.get("chunk_id") for row in baseline_context.get(qa["id"], [])
            }
            added = [item for item in context if item.get("chunk_id") not in baseline_ids]
            entity_context_rows = (
                strategy_data.get("entity_aware", {}).get("qa_evidence", {}).get(qa["id"], [])
                if strategy == "entity_field_aware" else []
            )
            candidate_chunk_ids = {item.get("chunk_id") for item in context}
            expected = qa.get("expected_evidence", [])
            relevant_additions = sum(
                any(
                    item.get("document_key") == evidence.get("document_key")
                    and item.get("page_number") == evidence.get("page_number")
                    and evidence.get("passage", "") in item.get("evidence_text", "")
                    for evidence in expected
                )
                for item in (_row(value, id_to_filename) for value in added)
            )
            relevant_present = sum(
                any(
                    item.get("document_key") == evidence.get("document_key")
                    and item.get("page_number") == evidence.get("page_number")
                    and evidence.get("passage", "") in item.get("evidence_text", "")
                    for item in context_by_id[qa["id"]]
                )
                for evidence in expected
            )
            predicted_fields = list(requested_fields(qa["question"])) if strategy == "entity_field_aware" else []
            labeled_fields = qa.get("field_targets")
            labeled_field_set = set(labeled_fields) if isinstance(labeled_fields, list) else set()
            field_status = qa.get("field_resolution_status")
            false_field_trigger = (
                strategy == "entity_field_aware"
                and bool(predicted_fields)
                and field_status in {"ambiguous", "invalid_alias", "missing_field"}
            )
            false_expansion = (bool(added) and not bool(expected)) or false_field_trigger
            query_diagnostics[strategy][qa["id"]] = {
                "alias_applied": alias_on,
                "requested_fields": predicted_fields,
                "field_targets_for_evaluation": labeled_fields if strategy == "entity_field_aware" else None,
                "field_resolution_status_for_evaluation": field_status if strategy == "entity_field_aware" else None,
                "correct_field_mappings": len(set(predicted_fields) & labeled_field_set) if labeled_fields is not None else None,
                "incorrect_field_mappings": len(set(predicted_fields) - labeled_field_set) if labeled_fields is not None else None,
                "missed_field_mappings": len(labeled_field_set - set(predicted_fields)) if labeled_fields is not None else None,
                "explicit_entity_documents": [id_to_filename[item] for item in requested],
                "context_rows_before_expansion": len(baseline_context.get(qa["id"], [])),
                "context_rows_after_entity_expansion": len(strategy_data.get("entity_aware", {}).get("qa_evidence", {}).get(qa["id"], [])),
                "context_rows_after_field_filtering": len(context),
                "unrequested_entity_context_rows": sum(
                    item.get("document_id") not in requested
                    for item in context
                ) if requested else 0,
                "evidence_added_vs_baseline_context": len(added),
                "table_rows_added_vs_baseline_context": sum(item.get("source_type") == "table" for item in added),
                "relevant_evidence_added": relevant_additions,
                "relevant_evidence_present": relevant_present,
                "relevant_evidence_missed": len(expected) - relevant_present,
                "irrelevant_evidence_added": len(added) - relevant_additions,
                "wrong_field_additions": sum(
                    bool(requested_fields(qa["question"]))
                    and not any(_matches_requested_field(field, item) for field in requested_fields(qa["question"]))
                    for item in added
                ),
                "context_rows_removed_vs_entity_aware": sum(
                    item.get("chunk_id") not in candidate_chunk_ids for item in entity_context_rows
                ),
                "wrong_entity_added": sum(
                    item.get("document_id") not in requested for item in added
                ) if requested else 0,
                "false_expansion_trigger": false_expansion,
                "missing_evidence_no_addition": not bool(expected) and not bool(added),
                "elapsed_ms": duration_ms,
            }
        prediction = make_prediction_document(
            retrieval_by_id, qa_evidence=context_by_id, top_k=k
        )
        strategy_data[strategy] = {
            "metrics": evaluate(labels, prediction, k=k)["metrics"],
            "retrieval": retrieval_by_id,
            "qa_evidence": context_by_id,
        }

    return {
        "dataset": {
            "ground_truth_description": labels.get("description"),
            "document_count": len(labels["documents"]),
            "qa_count": len(labels["qa_pairs"]),
            "top_k": k,
            "strategy_scope": "evaluation-only; same isolated index and authorized document_ids for all strategies",
        },
        "strategies": strategy_data,
        "query_diagnostics": query_diagnostics,
        "field_resolution_summary": _field_resolution_summary(labels, query_diagnostics["entity_field_aware"]),
        "safety_summary": {
            name: {
                "false_alias_triggers_on_unlabeled_questions": sum(
                    bool(row["alias_applied"])
                    and not labels["qa_pairs"][index].get("expected_evidence")
                    for index, row in enumerate(rows.values())
                ),
                "unrequested_entity_context_rows": sum(
                    row["unrequested_entity_context_rows"] for row in rows.values()
                ),
                "irrelevant_evidence_added": sum(
                    row["irrelevant_evidence_added"] for row in rows.values()
                ),
                "wrong_field_additions": sum(row["wrong_field_additions"] for row in rows.values()),
                "wrong_entity_added": sum(row["wrong_entity_added"] for row in rows.values()),
                "false_expansion_triggers": sum(row["false_expansion_trigger"] for row in rows.values()),
                "missing_evidence_cases_without_additions": sum(row["missing_evidence_no_addition"] for row in rows.values()),
            }
            for name, rows in query_diagnostics.items()
        },
        "latency_summary_ms": {
            name: {
                "mean": round(sum(row["elapsed_ms"] for row in values.values()) / max(1, len(values)), 3),
                "queries": len(values),
            }
            for name, values in query_diagnostics.items()
        },
    }


def build_in_memory_synthetic_index(labels: dict, index_dir: Path):
    """Run the app's PDF processor and indexer core without its async DB wrapper."""
    from app.rag.embeddings import EmbeddingModel
    from app.rag.indexer import DocumentIndexer
    from app.rag.retriever import Retriever
    from app.rag.vector_store import VectorStore
    from app.services.document_processor import DocumentProcessor

    processor = DocumentProcessor(upload_dir=index_dir / "uploads")
    documents = []
    for document_id, item in enumerate(labels["documents"], start=1):
        source = (Path(__file__).resolve().parents[1] / "evaluation" / item["source_pdf"]).resolve()
        evaluation_dir = Path(__file__).resolve().parents[1] / "evaluation"
        if evaluation_dir.resolve() not in source.parents or not source.is_file():
            raise ValueError(f"Missing or unsafe synthetic PDF source: {item['source_pdf']}")
        processed = processor._process_pdf(source, document_id)
        documents.append(SimpleNamespace(
            id=document_id,
            filename=item["document_key"],
            status="completed",
            metadata_json={"processing": {"status": "completed", "errors": []}, "pages": processed.pages},
            processed_text=processed.processed_text,
            page_count=processed.page_count,
        ))
    chunks, catalog_hash = DocumentIndexer.chunks_for_documents(documents)
    model = EmbeddingModel(local_files_only=True)
    store = VectorStore(str(index_dir / "vector_index"), embedding_model=model)
    store.build_index(chunks, catalog_hash=catalog_hash)
    return Retriever(store), store.metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument(
        "--additional-ground-truth", type=Path, action="append", default=[],
        help="Optional independent labels to merge in memory without modifying their files.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("-k must be at least 1")
    label_paths = [args.ground_truth, *args.additional_ground_truth]
    labels = merge_ground_truth_sets([load_json(path) for path in label_paths])
    validate_ground_truth(labels, require_sources=True)
    if args.output.exists():
        parser.error(f"Refusing to overwrite benchmark output: {args.output}")
    work_dir = args.work_dir
    if work_dir is not None:
        work_dir = work_dir.resolve()
        if work_dir.exists() and any(work_dir.iterdir()):
            parser.error(f"Refusing to use a non-empty work directory: {work_dir}")
        work_dir.mkdir(parents=True, exist_ok=True)
        retriever, metadata = build_in_memory_synthetic_index(labels, work_dir)
        result = compare_strategies(labels, retriever, metadata, k=args.k)
    else:
        with tempfile.TemporaryDirectory(prefix="documind-strategy-benchmark-") as temporary:
            retriever, metadata = build_in_memory_synthetic_index(labels, Path(temporary))
            result = compare_strategies(labels, retriever, metadata, k=args.k)
    result["dataset"]["ground_truth_inputs"] = [path.name for path in label_paths]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Strategy comparison: {args.output.resolve()}")
    for name, details in result["strategies"].items():
        print(f"[{name}]")
        for metric_name in (
            "retrieval_recall_at_k", "retrieval_evidence_recall_at_k",
            "retrieval_table_evidence_recall_at_k", "qa_context_evidence_recall",
            "qa_context_table_evidence_recall", "retrieval_document_scope_violations",
            "qa_context_document_scope_violations", "retrieval_evidence_metadata_validity",
            "qa_context_evidence_metadata_validity",
        ):
            print(f"{metric_name}: {details['metrics'].get(metric_name)}")
    print(f"Latency ms/query: {result['latency_summary_ms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
