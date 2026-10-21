"""Deterministic field-level evidence verification for document extractions."""
import re
from typing import Any


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def page_sources(document) -> list[dict[str, Any]]:
    """Return non-empty stored page sources, including table cells."""
    metadata = document.metadata_json or {}
    pages = metadata.get("pages") or []
    result = []
    for fallback, page in enumerate(pages, start=1):
        parts = [page.get("text", "")]
        for table in page.get("tables", []):
            rows = [table.get("headers", [])] + table.get("rows", [])
            for row in rows:
                if isinstance(row, (list, tuple)):
                    parts.extend(str(cell) for cell in row if cell is not None)
        if page.get("table_text"):
            parts.append(page["table_text"])
        source = "\n".join(part for part in parts if part)
        if source.strip():
            result.append({"page_number": page.get("page_number", fallback), "text": source})
    if not result and document.processed_text:
        # Legacy processed documents may predate persisted per-page metadata.
        chunks = re.split(r"(?m)^\[Page (\d+)\]\s*$", document.processed_text)
        if len(chunks) > 1:
            for index in range(1, len(chunks), 2):
                if chunks[index + 1].strip():
                    result.append({"page_number": int(chunks[index]), "text": chunks[index + 1].strip()})
        else:
            result.append({"page_number": None, "text": document.processed_text})
    return result


def page_aware_content(document) -> str:
    """Build prompt content with explicit source page boundaries."""
    pages = page_sources(document)
    return "\n\n".join(
        f"[Page {page['page_number']}]\n{page['text']}" if page["page_number"] is not None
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
                        "page_number": page["page_number"], "evidence_snippet": snippet,
                        "verification_status": "verified"}
    return {"raw_value": value, "normalized_value": normalized, "page_number": None,
            "evidence_snippet": None, "verification_status": "unverified"}


def build_provenance(data: dict[str, Any], evidence: Any, document) -> dict[str, dict[str, Any]]:
    pages = page_sources(document)
    evidence = evidence if isinstance(evidence, dict) else {}
    provenance = {}
    for field, value in data.items():
        item = verify_field(value, evidence.get(field), pages)
        item.update({"source_document_id": document.id, "source_filename": document.filename})
        provenance[field] = item
    return provenance
