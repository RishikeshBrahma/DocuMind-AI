"""Export extraction, validation, conflict, and source context to Excel."""
from datetime import datetime
import csv
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side


class ExcelExporter:
    """Create safe multi-sheet workbooks without changing stored records."""

    HEADERS = {
        "Summary": ["Metric", "Value", "Notes"],
        "Records": [
            "Document ID", "Filename", "Field", "Original value", "Reviewed value",
            "Page", "Evidence snippet", "Evidence verification", "Reviewed page",
            "Reviewed evidence snippet", "Reviewed evidence verification", "Review status",
            "Validation findings", "Conflict status", "Template ID", "Template version",
            "Reviewer", "Reviewed at",
        ],
        "Validation": ["Document ID", "Filename", "Field", "Issue type", "Severity", "Message"],
        "Source References": [
            "Document ID", "Filename", "Field", "Original value", "Reviewed value",
            "Data type", "Unit", "Document version", "Source page", "Source type",
            "Source identifier", "Supporting passage", "Evidence status", "Review status",
            "Template ID", "Template version", "Reviewer", "Reviewed at",
        ],
        "Conflicts": [
            "Conflict ID", "Entity", "Field", "Status", "Claim A document ID", "Claim A filename",
            "Claim A original value", "Claim A reviewed value", "Claim A page", "Claim A evidence",
            "Claim A evidence status", "Claim A reviewed page", "Claim A reviewed evidence",
            "Claim A reviewed evidence status", "Claim B document ID", "Claim B filename",
            "Claim B original value", "Claim B reviewed value", "Claim B page", "Claim B evidence",
            "Claim B evidence status", "Claim B reviewed page", "Claim B reviewed evidence",
            "Claim B reviewed evidence status", "Decision", "Resolution value", "Resolution evidence status",
        ],
        "Source Documents": ["Document ID", "Filename", "Status", "Page count"],
    }
    HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
    BORDER = Border(*(Side(style="thin") for _ in range(4)))

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(
        self, extraction, *, document=None, context: dict | None = None,
        conflicts: list[dict] | None = None, source_documents: dict | None = None,
    ) -> str:
        return self._export_workbook(
            [extraction], {extraction.id: context or {}},
            {extraction.document_id: document} if document else {},
            conflicts or [], source_documents or ({document.id: document} if document else {}),
            f"extraction_{extraction.document_id}",
        )

    def export_batch(
        self, extractions: list, *, contexts: dict | None = None,
        documents: dict | None = None, conflicts: list[dict] | None = None,
    ) -> str:
        return self._export_workbook(
            extractions, contexts or {}, documents or {}, conflicts or [], documents or {}, "batch_extraction"
        )

    def export_csv(self, extraction, *, document=None, context: dict | None = None) -> str:
        """Write a flat, provenance-complete CSV for one approved/reviewable record."""
        return self.export_csv_batch(
            [extraction], documents={extraction.document_id: document} if document else {},
            contexts={extraction.id: context or {}}, prefix=f"extraction_{extraction.document_id}",
        )

    def export_csv_batch(
        self, extractions: list, *, documents: dict | None = None,
        contexts: dict | None = None, prefix: str = "batch_extraction",
    ) -> str:
        """Write a multi-document CSV while retaining per-row source provenance."""
        documents, contexts = documents or {}, contexts or {}
        filepath = self._unique_path(prefix, suffix=".csv")
        with filepath.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "Document ID", "Filename", "Field", "Original value", "Reviewed value",
                "Data type", "Unit", "Document version", "Source page", "Source type",
                "Supporting passage", "Extraction method", "Validation status", "Review status",
                "Template ID", "Template version", "Reviewer", "Reviewed at",
            ])
            for extraction in extractions:
                context = contexts.get(extraction.id, {})
                document = documents.get(extraction.document_id)
                raw_data = context.get("raw_extracted_data", extraction.extracted_data or {})
                current_data = extraction.extracted_data or {}
                provenance = context.get("provenance", {})
                status = getattr(extraction, "review_status", "pending")
                reviewed = current_data if status in {"edited", "approved", "rejected"} else {}
                fields = list(dict.fromkeys([*raw_data, *current_data, *provenance]))
                for field in fields:
                    source = provenance.get(field, {})
                    values = [
                        extraction.document_id, getattr(document, "filename", None), field,
                        raw_data.get(field), reviewed.get(field), source.get("data_type"),
                        source.get("unit"), source.get("source_version_number"),
                        source.get("page_number"), source.get("source_type"),
                        source.get("evidence_snippet"), source.get("extraction_method"),
                        source.get("verification_status", "unavailable"), status,
                        getattr(extraction, "template_id", None), getattr(extraction, "template_version", None),
                        context.get("reviewer"), context.get("reviewed_at"),
                    ]
                    writer.writerow([_csv_safe(value) for value in values])
        logger.info("CSV export created: {}", filepath.name)
        return str(filepath)

    def _export_workbook(self, extractions, contexts, documents, conflicts, source_documents, prefix) -> str:
        workbook = Workbook()
        sheets = {"Summary": workbook.active}
        sheets["Summary"].title = "Summary"
        for name in ("Records", "Source References", "Validation", "Conflicts", "Source Documents"):
            sheets[name] = workbook.create_sheet(name)
        for name, worksheet in sheets.items():
            self._write_header(worksheet, self.HEADERS[name])

        conflict_status = {}
        for conflict in conflicts:
            for claim in conflict.get("claims", []):
                key = (claim.get("document_id"), conflict.get("field"))
                status = conflict.get("status", "unresolved")
                prior = conflict_status.get(key)
                conflict_status[key] = "unresolved" if "unresolved" in (prior, status) else status
            self._write_conflict(sheets["Conflicts"], conflict)

        for extraction in extractions:
            context = contexts.get(extraction.id, {})
            document = documents.get(extraction.document_id)
            raw_data = context.get("raw_extracted_data", extraction.extracted_data or {})
            current_data = extraction.extracted_data or {}
            provenance = context.get("provenance", {})
            findings = self._validation_findings(context.get("validation", {}))
            review_status = getattr(extraction, "review_status", "pending")
            reviewed_data = current_data if review_status in {"edited", "approved", "rejected"} else {}
            fields = list(dict.fromkeys([*raw_data.keys(), *current_data.keys(), *provenance.keys()]))
            for field in fields:
                field_findings = [item for item in findings if item["field"] == field]
                field_source = provenance.get(field, {})
                original_value = raw_data.get(field)
                reviewed_value = reviewed_data.get(field)
                self._append_row(sheets["Records"], [
                    extraction.document_id,
                    getattr(document, "filename", None),
                    field,
                    original_value,
                    reviewed_value,
                    field_source.get("page_number"),
                    field_source.get("evidence_snippet"),
                    field_source.get("verification_status", "unavailable"),
                    field_source.get("reviewed_page_number"),
                    field_source.get("reviewed_evidence_snippet"),
                    field_source.get("reviewed_verification_status"),
                    review_status,
                    "; ".join(item["message"] for item in field_findings),
                    conflict_status.get((extraction.document_id, field), "none"),
                    getattr(extraction, "template_id", None), getattr(extraction, "template_version", None),
                    context.get("reviewer"), context.get("reviewed_at"),
                ])
                self._append_row(sheets["Source References"], [
                    extraction.document_id,
                    getattr(document, "filename", None),
                    field,
                    original_value,
                    reviewed_value,
                    field_source.get("data_type"),
                    field_source.get("unit"),
                    field_source.get("source_version_number", getattr(document, "version_number", None)),
                    field_source.get("page_number"),
                    field_source.get("source_type"),
                    field_source.get("source_table_id") or field_source.get("source_chunk_id"),
                    field_source.get("evidence_snippet"),
                    field_source.get("verification_status", "unavailable"),
                    review_status,
                    getattr(extraction, "template_id", None), getattr(extraction, "template_version", None),
                    context.get("reviewer"), context.get("reviewed_at"),
                ])
            for finding in findings:
                self._append_row(sheets["Validation"], [
                    extraction.document_id, getattr(document, "filename", None),
                    finding["field"], finding["issue_type"], finding["severity"], finding["message"],
                ])

        for document_id, document in source_documents.items():
            self._append_row(sheets["Source Documents"], [
                document_id, getattr(document, "filename", None),
                getattr(document, "status", None), getattr(document, "page_count", None),
            ])
        self._write_summary(sheets["Summary"], sheets, extractions, conflicts, source_documents)
        for worksheet in sheets.values():
            self._auto_fit_columns(worksheet)

        filepath = self._unique_path(prefix)
        workbook.save(filepath)
        logger.info("Excel export created: {}", filepath.name)
        return str(filepath)

    def _write_summary(self, worksheet, sheets, extractions, conflicts, source_documents) -> None:
        """Add a concise, value-only export summary above the detail worksheets."""
        review_counts: dict[str, int] = {}
        for row in sheets["Records"].iter_rows(min_row=2, values_only=True):
            status = row[11] or "unknown"
            review_counts[status] = review_counts.get(status, 0) + 1
        unresolved = sum(
            1 for item in conflicts if item.get("status", "unresolved") == "unresolved"
        )
        document_names = [getattr(item, "filename", None) or str(key)
                          for key, item in source_documents.items()]
        summary_rows = [
            ("Generated at UTC", datetime.utcnow().isoformat(timespec="seconds"), "Export creation time."),
            ("Extraction records", len(extractions), "Number of extracted document records included."),
            ("Source documents", len(source_documents), "; ".join(document_names)),
            ("Extracted fields", max(0, sheets["Records"].max_row - 1), "One row per document field."),
            ("Pending review fields", review_counts.get("pending", 0), "Fields awaiting human review."),
            ("Edited fields", review_counts.get("edited", 0), "Fields with a saved manual correction."),
            ("Approved fields", review_counts.get("approved", 0), "Fields included in approved extractions."),
            ("Rejected fields", review_counts.get("rejected", 0), "Fields in rejected extractions."),
            ("Validation findings", max(0, sheets["Validation"].max_row - 1), "See the Validation worksheet."),
            ("Conflicts", len(conflicts), "See the Conflicts worksheet for source claims and decisions."),
            ("Unresolved conflicts", unresolved, "Conflicts without an explicit resolution."),
        ]
        for row in summary_rows:
            self._append_row(worksheet, list(row))

    def _validation_findings(self, validation: dict) -> list[dict]:
        findings = list(validation.get("quality_issues", []))
        findings.extend({
            "field": item.get("field", ""), "issue_type": "schema",
            "severity": "error", "message": item.get("message", "Schema validation failed."),
        } for item in validation.get("errors", []))
        return findings

    def _write_conflict(self, worksheet, conflict: dict) -> None:
        claims = conflict.get("claims", [{}, {}])
        claims = (claims + [{}, {}])[:2]
        resolution = conflict.get("resolution") or {}
        row = [conflict.get("conflict_id"), conflict.get("entity_key"), conflict.get("field"),
               conflict.get("status", "unresolved")]
        for claim in claims:
            row.extend([claim.get("document_id"), claim.get("filename"), claim.get("value"),
                        claim.get("reviewed_value"), claim.get("page_number"), claim.get("evidence_snippet"),
                        claim.get("verification_status"), claim.get("reviewed_page_number"),
                        claim.get("reviewed_evidence_snippet"), claim.get("reviewed_verification_status")])
        row.extend([resolution.get("decision"), resolution.get("resolution_value"),
                    resolution.get("resolution_evidence_status")])
        self._append_row(worksheet, row)

    def _append_row(self, worksheet, values: list[Any]) -> None:
        row_number = worksheet.max_row + 1
        for column, value in enumerate(values, 1):
            cell = worksheet.cell(row=row_number, column=column)
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value, ensure_ascii=False, default=str)
            if isinstance(value, str) and value.lstrip()[:1] in {"=", "+", "-", "@", "\t", "\r"}:
                value = "'" + value
            cell.value = value
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = self.BORDER

    def _write_header(self, worksheet, headers: list[str]) -> None:
        worksheet.append(headers)
        for cell in worksheet[1]:
            cell.fill = self.HEADER_FILL
            cell.font = self.HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = self.BORDER

    def _unique_path(self, prefix: str, suffix: str = ".xlsx") -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        while True:
            path = self.output_dir / f"{prefix}_{stamp}_{uuid4().hex[:10]}{suffix}"
            if not path.exists():
                return path

    def _auto_fit_columns(self, worksheet) -> None:
        for column in worksheet.columns:
            letter = column[0].column_letter
            max_length = max((len(str(cell.value)) for cell in column if cell.value is not None), default=0)
            worksheet.column_dimensions[letter].width = min(max_length + 2, 60)


def _csv_safe(value: Any) -> Any:
    """Prevent spreadsheet applications from evaluating untrusted cell formulas."""
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, str) and value.lstrip()[:1] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + value
    return value
