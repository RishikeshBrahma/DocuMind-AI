"""Cross-document contradiction detection."""
from typing import Any
from loguru import logger


class ConflictDetector:
    """Detect conflicts and contradictions across document extractions."""

    COMPARABLE_FIELDS = [
        "title", "authors", "publication_date", "doi",
        "key_findings", "conclusions", "methodology",
    ]

    def detect(self, extractions: list) -> list[dict]:
        """Detect conflicts across multiple extractions.

        Args:
            extractions: List of extraction objects with extracted_data.

        Returns:
            List of conflict dictionaries.
        """
        conflicts = []

        for i in range(len(extractions)):
            for j in range(i + 1, len(extractions)):
                data_a = extractions[i].extracted_data
                data_b = extractions[j].extracted_data
                doc_a = extractions[i].document_id
                doc_b = extractions[j].document_id

                for field in self.COMPARABLE_FIELDS:
                    if field in data_a and field in data_b:
                        conflict = self._compare_field(
                            field, data_a[field], data_b[field], doc_a, doc_b
                        )
                        if conflict:
                            conflicts.append(conflict)

        logger.info(f"Conflict detection: {len(conflicts)} conflicts found")
        return conflicts

    def _compare_field(
        self, field: str, value_a: Any, value_b: Any,
        doc_a: int, doc_b: int,
    ) -> dict | None:
        """Compare a specific field between two documents."""
        if value_a is None or value_b is None:
            return None

        if isinstance(value_a, str) and isinstance(value_b, str):
            if value_a.lower().strip() != value_b.lower().strip():
                return {
                    "field": field,
                    "document_a": doc_a,
                    "value_a": value_a,
                    "document_b": doc_b,
                    "value_b": value_b,
                    "conflict_type": "value_mismatch",
                }

        elif isinstance(value_a, list) and isinstance(value_b, list):
            set_a = set(str(v).lower() for v in value_a)
            set_b = set(str(v).lower() for v in value_b)
            if set_a != set_b:
                return {
                    "field": field,
                    "document_a": doc_a,
                    "value_a": value_a,
                    "document_b": doc_b,
                    "value_b": value_b,
                    "conflict_type": "list_mismatch",
                    "only_in_a": list(set_a - set_b),
                    "only_in_b": list(set_b - set_a),
                }

        return None
