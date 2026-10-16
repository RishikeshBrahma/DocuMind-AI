"""OCR fallback using Tesseract."""
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image
import pytesseract
from loguru import logger


class OCRProcessor:
    """Fallback OCR for scanned or image-based PDFs."""

    def __init__(self, dpi: int = 300, lang: str = "eng"):
        self.dpi = dpi
        self.lang = lang

    def needs_ocr(self, page_text: str, threshold: int = 50) -> bool:
        """Determine if a page needs OCR based on extracted text length."""
        return len(page_text.strip()) < threshold

    def ocr_page(self, pdf_path: str, page_num: int) -> str:
        """OCR a specific page of a PDF.

        Args:
            pdf_path: Path to the PDF file.
            page_num: 0-indexed page number.

        Returns:
            OCR-extracted text.
        """
        doc = fitz.open(pdf_path)
        page = doc[page_num]
        pix = page.get_pixmap(dpi=self.dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        doc.close()

        text = pytesseract.image_to_string(img, lang=self.lang)
        logger.debug(f"OCR completed for page {page_num + 1}: {len(text)} chars")
        return text

    def ocr_document(self, pdf_path: str, pages: dict[int, str]) -> dict[int, str]:
        """OCR pages that have insufficient text.

        Args:
            pdf_path: Path to the PDF file.
            pages: Existing extracted text per page.

        Returns:
            Updated pages dictionary with OCR text where needed.
        """
        updated = dict(pages)
        for page_num, text in pages.items():
            if self.needs_ocr(text):
                logger.info(f"Running OCR on page {page_num}")
                updated[page_num] = self.ocr_page(pdf_path, page_num - 1)
        return updated
