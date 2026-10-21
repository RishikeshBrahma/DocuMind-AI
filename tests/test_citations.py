"""Tests for citation extraction."""
import pytest
from app.rag.citations import CitationExtractor


class TestCitationExtractor:
    """Test suite for CitationExtractor."""

    def setup_method(self):
        self.extractor = CitationExtractor()

    def test_extract_inline_citations(self):
        """Test extraction of inline citation patterns."""
        answer = "The study found X [Doc 1, Page 3] and Y [Doc 2, Page 7]."
        passages = [
            {"document_id": 1, "page_number": 3, "text": "Study X", "score": 0.9},
            {"document_id": 2, "page_number": 7, "text": "Study Y", "score": 0.8},
        ]
        citations = self.extractor.extract_citations(answer, passages)
        assert len(citations) >= 2

    def test_no_citations(self):
        """Test handling of answer without citation patterns."""
        answer = "A general answer without specific citations."
        passages = [
            {"document_id": 1, "page_number": 1, "text": "Source", "score": 0.7},
        ]
        citations = self.extractor.extract_citations(answer, passages)
        # Retrieved passages are not citations unless the answer cites them.
        assert citations == []

    def test_document_pattern(self):
        """Test Document (full word) pattern."""
        answer = "According to [Document 3, Page 12], the results show..."
        passages = [
            {"document_id": 3, "page_number": 12, "text": "Results", "score": 0.95},
        ]
        citations = self.extractor.extract_citations(answer, passages)
        assert any(c["document_id"] == 3 for c in citations)
