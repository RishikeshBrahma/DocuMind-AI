"""PDF text extraction using PyMuPDF."""
from pathlib import Path

import fitz  # PyMuPDF
from loguru import logger


class PDFParser:
    """Extract text content from PDF documents."""

    def extract_text(self, file_path: str) -> dict:
        """Extract text from all pages of a PDF.

        Args:
            file_path: Path to the PDF file.

        Returns:
            Dictionary with page numbers as keys and text as values.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        pages = {}
        try:
            doc = fitz.open(str(path))
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text")
                pages[page_num + 1] = text
            doc.close()
            logger.info(f"Extracted text from {len(pages)} pages: {path.name}")
        except Exception as e:
            logger.error(f"Failed to extract text from {path.name}: {e}")
            raise

        return pages

    def extract_metadata(self, file_path: str) -> dict:
        """Extract PDF metadata."""
        doc = fitz.open(file_path)
        metadata = doc.metadata
        metadata["page_count"] = len(doc)
        doc.close()
        return metadata

    def extract_text_blocks(self, file_path: str) -> list[dict]:
        """Extract text blocks with their original PyMuPDF page coordinates."""
        doc = fitz.open(file_path)
        blocks = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            for block in page.get_text("blocks"):
                if len(block) < 7 or not isinstance(block[4], str) or not block[4].strip():
                    continue
                blocks.append({
                    "page": page_num + 1,
                    "x0": block[0],
                    "y0": block[1],
                    "x1": block[2],
                    "y1": block[3],
                    "text": block[4],
                    "block_type": block[6],
                })
        doc.close()
        return blocks

    def extract_text_geometry(self, file_path: str) -> dict[int, list[dict]]:
        """Return actual native-text block boxes grouped by one-based page.

        OCR-created text has no trustworthy PDF text coordinates and is not
        represented here. Coordinates are copied from PyMuPDF's source page.
        """
        pages: dict[int, list[dict]] = {}
        for block in self.extract_text_blocks(file_path):
            page = block.get("page")
            if not isinstance(page, int) or page < 1:
                continue
            rect = [block.get("x0"), block.get("y0"), block.get("x1"), block.get("y1")]
            if not all(isinstance(value, (int, float)) for value in rect):
                continue
            pages.setdefault(page, []).append({
                "bbox": [float(value) for value in rect],
                "text": block["text"],
                "block_type": block.get("block_type"),
            })
        return pages
