"""Tests for RAG retrieval."""
import pytest
from app.rag.chunker import TextChunker


class TestTextChunker:
    """Test suite for TextChunker."""

    def setup_method(self):
        self.chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    def test_short_text(self):
        """Test chunking text shorter than chunk_size."""
        pages = {1: "Short text."}
        chunks = self.chunker.chunk_pages(pages, document_id=1)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Short text."
        assert chunks[0]["page_number"] == 1

    def test_long_text_chunking(self):
        """Test that long text is split into multiple chunks."""
        pages = {1: "Word " * 100}  # ~500 chars
        chunks = self.chunker.chunk_pages(pages, document_id=1)
        assert len(chunks) > 1

    def test_multiple_pages(self):
        """Test chunking across multiple pages."""
        pages = {1: "Page one content.", 2: "Page two content."}
        chunks = self.chunker.chunk_pages(pages, document_id=1)
        assert len(chunks) == 2
        assert chunks[0]["page_number"] == 1
        assert chunks[1]["page_number"] == 2

    def test_empty_page(self):
        """Test handling of empty pages."""
        pages = {1: "Content.", 2: "   ", 3: "More content."}
        chunks = self.chunker.chunk_pages(pages, document_id=1)
        page_nums = [c["page_number"] for c in chunks]
        assert 2 not in page_nums

    def test_metadata(self):
        """Test chunk metadata."""
        pages = {5: "Some text."}
        chunks = self.chunker.chunk_pages(pages, document_id=42)
        assert chunks[0]["metadata"]["source_page"] == 5
        assert chunks[0]["metadata"]["document_id"] == 42
