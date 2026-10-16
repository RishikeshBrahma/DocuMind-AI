"""Tests for conflict detection."""
import pytest
from unittest.mock import MagicMock

from app.validation.conflict_detector import ConflictDetector


class TestConflictDetector:
    """Test suite for ConflictDetector."""

    def setup_method(self):
        self.detector = ConflictDetector()

    def _make_extraction(self, doc_id: int, data: dict):
        """Create a mock extraction."""
        ext = MagicMock()
        ext.document_id = doc_id
        ext.extracted_data = data
        return ext

    def test_no_conflicts(self):
        """Test with identical data."""
        ext1 = self._make_extraction(1, {"title": "Same Title"})
        ext2 = self._make_extraction(2, {"title": "Same Title"})
        conflicts = self.detector.detect([ext1, ext2])
        assert len(conflicts) == 0

    def test_title_conflict(self):
        """Test detection of title conflict."""
        ext1 = self._make_extraction(1, {"title": "Title A"})
        ext2 = self._make_extraction(2, {"title": "Title B"})
        conflicts = self.detector.detect([ext1, ext2])
        assert len(conflicts) > 0
        assert conflicts[0]["field"] == "title"

    def test_list_conflict(self):
        """Test detection of list value conflicts."""
        ext1 = self._make_extraction(1, {"authors": ["Alice", "Bob"]})
        ext2 = self._make_extraction(2, {"authors": ["Alice", "Charlie"]})
        conflicts = self.detector.detect([ext1, ext2])
        assert any(c["field"] == "authors" for c in conflicts)

    def test_null_values_no_conflict(self):
        """Test that null values don't trigger conflicts."""
        ext1 = self._make_extraction(1, {"doi": None})
        ext2 = self._make_extraction(2, {"doi": "10.1234/test"})
        conflicts = self.detector.detect([ext1, ext2])
        assert len(conflicts) == 0
