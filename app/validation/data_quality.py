"""Data quality checks for missing fields, duplicates, and anomalies."""
from typing import Any
from loguru import logger


class DataQualityChecker:
    """Check extracted data for quality issues."""

    REQUIRED_FIELDS = ["title", "authors", "abstract"]

    def check(self, data: dict[str, Any]) -> list[dict]:
        """Run all quality checks on extracted data.

        Returns:
            List of issue dictionaries.
        """
        issues = []
        issues.extend(self.check_missing_fields(data))
        issues.extend(self.check_empty_values(data))
        issues.extend(self.check_duplicates(data))
        issues.extend(self.check_plausibility(data))
        logger.info(f"Data quality check: {len(issues)} issues found")
        return issues

    def check_missing_fields(self, data: dict[str, Any]) -> list[dict]:
        """Check for required fields that are missing."""
        issues = []
        for field in self.REQUIRED_FIELDS:
            if field not in data or data[field] is None:
                issues.append({
                    "field": field,
                    "issue_type": "missing",
                    "message": f"Required field '{field}' is missing.",
                    "severity": "error",
                })
        return issues

    def check_empty_values(self, data: dict[str, Any]) -> list[dict]:
        """Check for fields with empty values."""
        issues = []
        for field, value in data.items():
            if isinstance(value, str) and not value.strip():
                issues.append({
                    "field": field,
                    "issue_type": "invalid",
                    "message": f"Field '{field}' has an empty value.",
                    "severity": "warning",
                })
        return issues

    def check_duplicates(self, data: dict[str, Any]) -> list[dict]:
        """Check for duplicate values in list fields."""
        issues = []
        for field, value in data.items():
            if isinstance(value, list) and len(value) != len(set(str(v) for v in value)):
                issues.append({
                    "field": field,
                    "issue_type": "duplicate",
                    "message": f"Field '{field}' contains duplicate values.",
                    "severity": "warning",
                })
        return issues

    def check_plausibility(self, data: dict[str, Any]) -> list[dict]:
        """Check for implausible values."""
        issues = []
        if "publication_date" in data and data["publication_date"]:
            date_str = str(data["publication_date"])
            if len(date_str) < 4:
                issues.append({
                    "field": "publication_date",
                    "issue_type": "invalid",
                    "message": "Publication date seems implausible.",
                    "severity": "warning",
                })
        return issues
