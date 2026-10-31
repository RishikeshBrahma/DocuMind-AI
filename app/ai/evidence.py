"""Deterministic field-level evidence verification for document extractions."""
import re
from datetime import date
from typing import Any


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def page_sources(document) -> list[dict[str, Any]]:
    """Return non-empty stored page sources, including table cells."""
    metadata = document.metadata_json or {}
    pages = metadata.get("pages") or []
    result = []
    for fallback, page in enumerate(pages, start=1):
        page_number = page.get("page_number", fallback)
        text = page.get("text", "")
        if isinstance(text, str) and text.strip():
            result.append({"page_number": page_number, "source_type": "text", "text": text})
        tables = page.get("tables") or []
        table_sources = []
        for offset, table in enumerate(tables, start=1):
            if not isinstance(table, dict):
                continue
            rows = [table.get("headers", [])] + table.get("rows", [])
            lines = [
                " | ".join(str(cell) for cell in row if cell is not None)
                for row in rows if isinstance(row, (list, tuple))
            ]
            table_text = "\n".join(line for line in lines if line.strip())
            if table_text:
                raw_index = table.get("table_index")
                table_number = raw_index + 1 if isinstance(raw_index, int) and raw_index >= 0 else offset
                table_sources.append({
                    "page_number": page_number,
                    "source_type": "table",
                    "source_table_id": f"page-{page_number}-table-{table_number}",
                    "text": table_text,
                })
        if table_sources:
            result.extend(table_sources)
        else:
            table_text = page.get("table_text", "")
            if not table_text:
                table_lines = []
                for table in tables:
                    if not isinstance(table, dict):
                        continue
                    rows = [table.get("headers", [])] + table.get("rows", [])
                    table_lines.extend(" | ".join(str(cell) for cell in row if cell is not None)
                                       for row in rows if isinstance(row, (list, tuple)))
                table_text = "\n".join(table_lines)
            if isinstance(table_text, str) and table_text.strip():
                result.append({"page_number": page_number, "source_type": "table", "text": table_text})
    if not result and document.processed_text:
        # Legacy processed documents may predate persisted per-page metadata.
        chunks = re.split(r"(?m)^\[Page (\d+)\]\s*$", document.processed_text)
        if len(chunks) > 1:
            for index in range(1, len(chunks), 2):
                if chunks[index + 1].strip():
                    result.append({"page_number": int(chunks[index]), "source_type": "text",
                                   "text": chunks[index + 1].strip()})
        else:
            result.append({"page_number": None, "source_type": "text", "text": document.processed_text})
    return result


def page_aware_content(document) -> str:
    """Build prompt content with explicit source page boundaries."""
    pages = page_sources(document)
    return "\n\n".join(
                f"[Page {page['page_number']}, Table {page['source_table_id'].rsplit('-', 1)[-1]}]\n{page['text']}"
                if page.get("source_type") == "table" and page.get("source_table_id")
                else f"[Page {page['page_number']}]\n{page['text']}" if page["page_number"] is not None
        else f"[Page unknown]\n{page['text']}"
        for page in pages
    )


def _value_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return value


def verify_field(value: Any, evidence: Any, pages: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify model evidence against stored text; never trust its page claim."""
    normalized = _value_text(value)
    if value is None:
        status = "not_found"
        return {"raw_value": value, "normalized_value": normalized, "page_number": None,
                "evidence_snippet": None, "verification_status": status}

    candidates = []
    if isinstance(evidence, dict) and isinstance(evidence.get("snippet"), str):
        candidates.append(evidence["snippet"].strip())
    if isinstance(value, str) and value.strip():
        candidates.append(value.strip())
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        candidates.append(str(value))

    for candidate in candidates:
        if not candidate.split():
            continue
        pattern = re.compile(r"\s+".join(re.escape(part) for part in candidate.split()), re.IGNORECASE)
        for page in pages:
            source = page["text"]
            match = pattern.search(source)
            if match:
                snippet = match.group(0)
                return {"raw_value": value, "normalized_value": normalized,
                        "page_number": page["page_number"], "source_type": page.get("source_type"),
                        "source_table_id": page.get("source_table_id"),
                        "evidence_snippet": snippet,
                        "verification_status": "verified"}
    return {"raw_value": value, "normalized_value": normalized, "page_number": None,
            "source_type": None, "evidence_snippet": None, "verification_status": "unverified"}


def _matches_type(value: Any, data_type: str) -> bool:
    if value is None:
        return True
    if data_type in {"text", "string"}:
        return isinstance(value, str)
    if data_type in {"integer", "number", "decimal"}:
        if data_type == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if data_type == "currency":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)) or (
            isinstance(value, str) and bool(re.search(r"(?:USD|EUR|GBP|[$€£])\s*\d", value, re.I))
        )
    if data_type == "percentage":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)) or (
            isinstance(value, str) and bool(re.search(r"-?\d+(?:\.\d+)?\s*(?:%|percent)", value, re.I))
        )
    if data_type == "_legacy_integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if data_type == "boolean":
        return isinstance(value, bool)
    if data_type == "date":
        if not isinstance(value, str):
            return False
        try:
            date.fromisoformat(value)
            return True
        except ValueError:
            return False
    if data_type == "list":
        return isinstance(value, list)
    if data_type == "object":
        return isinstance(value, dict)
    return False


def build_provenance(
    data: dict[str, Any], evidence: Any, document,
    field_specs: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    pages = page_sources(document)
    evidence = evidence if isinstance(evidence, dict) else {}
    specs = {item.get("name"): item for item in (field_specs or []) if isinstance(item, dict)}
    provenance = {}
    for field, value in data.items():
        item = verify_field(value, evidence.get(field), pages)
        spec = specs.get(field, {})
        data_type = spec.get("data_type")
        if data_type and not _matches_type(value, data_type):
            item["verification_status"] = "invalid_format"
        item.update({"source_document_id": document.id, "source_filename": document.filename})
        item.update({
            "source_version_number": getattr(document, "version_number", 1),
            "data_type": data_type,
            "unit": spec.get("unit"),
            "required": bool(spec.get("required", False)),
            "extraction_method": "llm_json",
            "review_status": "pending",
            "validation_status": item.get("verification_status", "unverified"),
        })
        provenance[field] = item
    return provenance
