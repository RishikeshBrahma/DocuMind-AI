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
        ext.id = doc_id
        ext.review_status = "pending"
        ext.extracted_data = {"doi": "10.1000/shared", **data}
        return ext

    def _make_raw_extraction(self, doc_id: int, data: dict):
        ext = MagicMock()
        ext.document_id = doc_id
        ext.id = doc_id
        ext.review_status = "pending"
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

    def test_different_entities_do_not_conflict(self):
        ext1 = self._make_extraction(1, {"title": "Paper One", "doi": "10.1000/one", "authors": ["Alice"]})
        ext2 = self._make_extraction(2, {"title": "Paper Two", "doi": "10.1000/two", "authors": ["Bob"]})
        assert self.detector.detect([ext1, ext2]) == []

    def test_claims_retain_provenance_and_begin_unresolved(self):
        ext1 = self._make_extraction(1, {"title": "Same Paper", "authors": ["Alice"]})
        ext2 = self._make_extraction(2, {"title": "same paper", "authors": ["Bob"]})
        documents = {1: MagicMock(filename="one.pdf"), 2: MagicMock(filename="two.pdf")}
        contexts = {
            1: {"raw_extracted_data": ext1.extracted_data, "provenance": {"authors": {
                "page_number": 2, "evidence_snippet": "Alice", "verification_status": "verified"}}},
            2: {"raw_extracted_data": ext2.extracted_data, "provenance": {"authors": {
                "page_number": 3, "evidence_snippet": "Bob", "verification_status": "unverified"}}},
        }
        conflict = self.detector.detect([ext1, ext2], documents=documents, contexts=contexts)[0]
        assert conflict["status"] == "unresolved"
        assert conflict["claims"][0]["filename"] == "one.pdf"
        assert conflict["claims"][0]["page_number"] == 2
        assert conflict["claims"][0]["evidence_snippet"] == "Alice"
        assert conflict["claims"][1]["verification_status"] == "unverified"

    def test_cedar_entity_matches_despite_different_titles_and_trial_ids(self):
        cedar_a = self._make_raw_extraction(1, {
            "title": "Synthetic Cedar Trial A", "entity": "Cedar Trial",
            "trial_id": "SYN-CEDAR-A", "enrollment": 40,
        })
        cedar_b = self._make_raw_extraction(2, {
            "title": "Synthetic Cedar Trial B", "entity": "Cedar Trial",
            "trial_id": "SYN-CEDAR-B", "enrollment": 44,
        })
        documents = {1: MagicMock(filename="synthetic_cedar_a.pdf"),
                     2: MagicMock(filename="synthetic_cedar_b.pdf")}
        contexts = {
            1: {"raw_extracted_data": cedar_a.extracted_data, "provenance": {
                "entity": {"page_number": 1, "evidence_snippet": "Entity: Cedar Trial", "verification_status": "verified"},
                "trial_id": {"page_number": 1, "evidence_snippet": "SYN-CEDAR-A", "verification_status": "verified"},
                "enrollment": {"page_number": 1, "evidence_snippet": "| Enrollment | 40 |", "verification_status": "verified"},
            }},
            2: {"raw_extracted_data": cedar_b.extracted_data, "provenance": {
                "entity": {"page_number": 1, "evidence_snippet": "Entity: Cedar Trial", "verification_status": "verified"},
                "trial_id": {"page_number": 1, "evidence_snippet": "SYN-CEDAR-B", "verification_status": "verified"},
                "enrollment": {"page_number": 1, "evidence_snippet": "| Enrollment | 44 |", "verification_status": "verified"},
            }},
        }
        conflicts, ambiguities = self.detector.detect_with_ambiguities(
            [cedar_a, cedar_b], documents=documents, contexts=contexts
        )
        enrollment = next(item for item in conflicts if item["field"] == "enrollment")
        assert not ambiguities
        assert enrollment["entity_key"] == "entity:cedar trial"
        assert enrollment["identity_status"] == "explicit_entity_match_with_identifier_disagreement"
        assert enrollment["value_a"] == 40 and enrollment["value_b"] == 44
        assert enrollment["claims"][0]["evidence_snippet"] == "| Enrollment | 40 |"
        assert enrollment["identity_ambiguities"] == [{
            "type": "stable_identifier_disagreement", "field": "trial_id",
            "value_a": "SYN-CEDAR-A", "value_b": "SYN-CEDAR-B",
        }]
        assert enrollment["identity_evidence"][0]["signals"]["trial_id"]["value"] == "SYN-CEDAR-A"
        assert enrollment["identity_evidence"][0]["signals"]["trial_id"]["evidence_snippet"] == "SYN-CEDAR-A"

    def test_birch_remains_distinct_from_cedar_despite_same_field(self):
        cedar = self._make_raw_extraction(1, {
            "title": "Synthetic Cedar Trial A", "entity": "Cedar Trial",
            "trial_id": "SYN-CEDAR-A", "enrollment": 40,
        })
        birch = self._make_raw_extraction(2, {
            "title": "Synthetic Birch Trial", "entity": "Birch Trial",
            "trial_id": "SYN-BIRCH", "enrollment": 44,
        })
        conflicts, ambiguities = self.detector.detect_with_ambiguities([cedar, birch])
        assert conflicts == []
        assert ambiguities == []

    def test_identical_titles_with_different_stable_identifiers_are_ambiguous(self):
        first = self._make_raw_extraction(1, {
            "title": "Repeated Paper Title", "trial_id": "TRIAL-ONE", "authors": ["Alice"],
        })
        second = self._make_raw_extraction(2, {
            "title": "Repeated Paper Title", "trial_id": "TRIAL-TWO", "authors": ["Bob"],
        })
        conflicts, ambiguities = self.detector.detect_with_ambiguities([first, second])
        assert conflicts == []
        assert len(ambiguities) == 1
        assert ambiguities[0]["status"] == "ambiguous"
        assert "stable identifiers disagree" in ambiguities[0]["reason"]
        assert ambiguities[0]["documents"][0]["signals"]["trial_id"]["value"] == "TRIAL-ONE"

    def test_different_titles_with_same_explicit_entity_match(self):
        first = self._make_raw_extraction(1, {
            "title": "Report One", "entity": "Cedar Trial", "enrollment": 40,
        })
        second = self._make_raw_extraction(2, {
            "title": "Report Two", "entity": " cedar trial ", "enrollment": 44,
        })
        conflicts, ambiguities = self.detector.detect_with_ambiguities([first, second])
        assert any(item["field"] == "enrollment" for item in conflicts)
        assert not ambiguities

    def test_missing_entity_labels_use_exact_title_only_without_identifier_conflict(self):
        first = self._make_raw_extraction(1, {"title": "Same Exact Title", "authors": ["Alice"]})
        second = self._make_raw_extraction(2, {"title": "same exact title", "authors": ["Bob"]})
        conflicts, ambiguities = self.detector.detect_with_ambiguities([first, second])
        assert any(item["field"] == "authors" for item in conflicts)
        assert not ambiguities

        unrelated_a = self._make_raw_extraction(3, {"authors": ["Alice"], "enrollment": 40})
        unrelated_b = self._make_raw_extraction(4, {"authors": ["Bob"], "enrollment": 44})
        conflicts, ambiguities = self.detector.detect_with_ambiguities([unrelated_a, unrelated_b])
        assert conflicts == []
        assert ambiguities == []

    def test_shared_identifier_with_contradictory_entity_labels_is_flagged(self):
        first = self._make_raw_extraction(1, {
            "title": "Paper One", "entity": "Cedar Trial", "doi": "10.1000/shared", "authors": ["Alice"],
        })
        second = self._make_raw_extraction(2, {
            "title": "Paper Two", "entity": "Birch Trial", "doi": "10.1000/shared", "authors": ["Bob"],
        })
        conflicts, ambiguities = self.detector.detect_with_ambiguities([first, second])
        authors = next(item for item in conflicts if item["field"] == "authors")
        assert not ambiguities
        assert authors["identity_status"] == "shared_identifier_with_conflicting_signals"
        assert authors["identity_ambiguities"][0]["type"] == "explicit_entity_disagreement"
        assert authors["identity_evidence"][1]["signals"]["entity"]["value"] == "Birch Trial"
