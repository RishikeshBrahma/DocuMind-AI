"""Tests for validation module."""
import pytest
from app.validation.schema_validator import SchemaValidator
from app.validation.data_quality import DataQualityChecker


class TestSchemaValidator:
    """Test suite for SchemaValidator."""

    def setup_method(self):
        self.validator = SchemaValidator()

    def test_valid_data(self):
        """Test validation with valid data."""
        data = {"title": "Test Paper", "authors": ["Author 1"]}
        result = self.validator.validate(data)
        assert result["valid"] is True

    def test_missing_required_field(self):
        """Test validation with missing title."""
        data = {"authors": ["Author 1"]}
        result = self.validator.validate(data)
        assert result["valid"] is False

    def test_unknown_schema_type(self):
        """Test validation with unknown schema type."""
        result = self.validator.validate({"title": "Test"}, schema_type="unknown")
        assert result["valid"] is True


class TestDataQualityChecker:
    """Test suite for DataQualityChecker."""

    def setup_method(self):
        self.checker = DataQualityChecker()

    def test_missing_fields(self):
        """Test detection of missing required fields."""
        data = {"journal": "Nature"}
        issues = self.checker.check(data)
        missing_issues = [i for i in issues if i["issue_type"] == "missing"]
        assert len(missing_issues) > 0

    def test_empty_values(self):
        """Test detection of empty values."""
        data = {"title": "Test", "authors": ["A"], "abstract": "  "}
        issues = self.checker.check(data)
        empty_issues = [i for i in issues if i["issue_type"] == "invalid"]
        assert len(empty_issues) > 0

    def test_duplicates(self):
        """Test detection of duplicate values."""
        data = {"title": "T", "authors": ["A", "A"], "abstract": "X"}
        issues = self.checker.check(data)
        dup_issues = [i for i in issues if i["issue_type"] == "duplicate"]
        assert len(dup_issues) > 0

    def test_clean_data(self):
        """Test with clean data."""
        data = {
            "title": "Good Paper",
            "authors": ["Author 1", "Author 2"],
            "abstract": "A valid abstract.",
            "publication_date": "2024-01-15",
        }
        issues = self.checker.check(data)
        assert len(issues) == 0
