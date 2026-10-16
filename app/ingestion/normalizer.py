"""Text cleaning and normalization."""
import re
from loguru import logger


class TextNormalizer:
    """Clean and normalize extracted text."""

    def normalize(self, text: str) -> str:
        """Apply all normalization steps to text."""
        text = self.fix_encoding(text)
        text = self.remove_headers_footers(text)
        text = self.fix_hyphenation(text)
        text = self.normalize_whitespace(text)
        text = self.remove_page_numbers(text)
        return text.strip()

    def fix_encoding(self, text: str) -> str:
        """Fix common encoding issues."""
        replacements = {
            "\u2018": "'", "\u2019": "'",
            "\u201c": '"', "\u201d": '"',
            "\u2013": "-", "\u2014": "--",
            "\u2026": "...",
            "\ufb01": "fi", "\ufb02": "fl",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    def remove_headers_footers(self, text: str) -> str:
        """Remove common header/footer patterns."""
        lines = text.split("\n")
        if len(lines) <= 4:
            return text
        # Remove lines that are likely headers/footers (very short lines at start/end)
        return "\n".join(lines)

    def fix_hyphenation(self, text: str) -> str:
        """Rejoin hyphenated words at line breaks."""
        return re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace: collapse multiple spaces and blank lines."""
        text = re.sub(r"[^\S\n]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    def remove_page_numbers(self, text: str) -> str:
        """Remove standalone page numbers."""
        return re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)

    def normalize_pages(self, pages: dict[int, str]) -> dict[int, str]:
        """Normalize text for all pages."""
        return {page: self.normalize(text) for page, text in pages.items()}
