"""Table extraction from PDFs using pdfplumber."""
from pathlib import Path

import pdfplumber
from loguru import logger


class TableExtractor:
    """Extract tables from PDF documents."""

    def extract_tables(self, file_path: str) -> list[dict]:
        """Extract all tables from a PDF.

        Args:
            file_path: Path to the PDF file.

        Returns:
            List of tables with page numbers and data.
        """
        path = Path(file_path)
        tables = []

        try:
            with pdfplumber.open(str(path)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    page_tables = page.extract_tables()
                    for idx, table in enumerate(page_tables):
                        if table:
                            tables.append({
                                "page": page_num,
                                "table_index": idx,
                                "headers": table[0] if table else [],
                                "rows": table[1:] if len(table) > 1 else [],
                                "raw": table,
                            })
            logger.info(f"Extracted {len(tables)} tables from {path.name}")
        except Exception as e:
            logger.error(f"Table extraction failed for {path.name}: {e}")
            raise

        return tables

    def tables_to_markdown(self, tables: list[dict]) -> str:
        """Convert extracted tables to Markdown format."""
        markdown_parts = []
        for table in tables:
            headers = table.get("headers", [])
            rows = table.get("rows", [])
            if not headers:
                continue

            header_line = "| " + " | ".join(str(h or "") for h in headers) + " |"
            separator = "| " + " | ".join("---" for _ in headers) + " |"
            row_lines = [
                "| " + " | ".join(str(cell or "") for cell in row) + " |"
                for row in rows
            ]
            markdown_parts.append(
                f"**Page {table['page']}, Table {table['table_index'] + 1}**\n"
                + "\n".join([header_line, separator] + row_lines)
            )
        return "\n\n".join(markdown_parts)
