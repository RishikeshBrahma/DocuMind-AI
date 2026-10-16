"""Tests for extraction chain and response parser."""
import pytest
from app.ai.response_parser import ResponseParser


class TestResponseParser:
    """Test suite for ResponseParser."""

    def setup_method(self):
        self.parser = ResponseParser()

    def test_parse_clean_json(self):
        """Test parsing clean JSON."""
        result = self.parser.parse_json('{"title": "Test Paper"}')
        assert result["title"] == "Test Paper"

    def test_parse_json_with_code_block(self):
        """Test parsing JSON wrapped in markdown code block."""
        response = '```json\n{"title": "Test"}\n```'
        result = self.parser.parse_json(response)
        assert result["title"] == "Test"

    def test_parse_json_with_surrounding_text(self):
        """Test parsing JSON with surrounding text."""
        response = 'Here is the result: {"key": "value"} Done.'
        result = self.parser.parse_json(response)
        assert result["key"] == "value"

    def test_parse_invalid_json(self):
        """Test handling of invalid JSON."""
        result = self.parser.parse_json("not json at all")
        assert "parse_error" in result

    def test_extract_list(self):
        """Test list extraction."""
        response = "1. Item one\n2. Item two\n3. Item three"
        items = self.parser.extract_list(response)
        assert len(items) == 3
        assert items[0] == "Item one"
