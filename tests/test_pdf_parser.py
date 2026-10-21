"""Tests for PDF parser."""
import pytest
from unittest.mock import patch, MagicMock

from app.ingestion.pdf_parser import PDFParser


class TestPDFParser:
    """Test suite for PDFParser."""

    def test_extract_text_file_not_found(self):
        """Test that FileNotFoundError is raised for missing files."""
        parser = PDFParser()
        with pytest.raises(FileNotFoundError):
            parser.extract_text("nonexistent.pdf")

    @patch("app.ingestion.pdf_parser.fitz.open")
    def test_extract_text_success(self, mock_open, tmp_path):
        """Test successful text extraction."""
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = "Sample text content"
        mock_doc.__len__ = lambda self: 1
        mock_doc.__iter__ = lambda self: iter([mock_page])
        mock_doc.__getitem__ = lambda self, idx: mock_page
        mock_open.return_value = mock_doc
        source = tmp_path / "test.pdf"
        source.touch()

        parser = PDFParser()
        pages = parser.extract_text(str(source))
        assert pages == {1: "Sample text content"}
        mock_open.assert_called_once_with(str(source))

    @patch("app.ingestion.pdf_parser.fitz.open")
    def test_extract_metadata(self, mock_open):
        """Test metadata extraction."""
        mock_doc = MagicMock()
        mock_doc.metadata = {"title": "Test", "author": "Author"}
        mock_doc.__len__ = lambda self: 5
        mock_open.return_value = mock_doc

        parser = PDFParser()
        metadata = parser.extract_metadata("test.pdf")
        assert metadata["title"] == "Test"
        assert metadata["page_count"] == 5
