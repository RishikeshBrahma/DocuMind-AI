"""Excel export using OpenPyXL."""
from pathlib import Path
from datetime import datetime
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from loguru import logger


class ExcelExporter:
    """Export extracted data to formatted Excel files."""

    HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
    BORDER = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(self, extraction) -> str:
        """Export a single extraction to Excel.

        Args:
            extraction: Extraction object with extracted_data.

        Returns:
            Path to the generated Excel file.
        """
        wb = Workbook()
        ws = wb.active
        ws.title = "Extracted Data"

        data = extraction.extracted_data
        self._write_header(ws, ["Field", "Value"])
        row = 2
        for field, value in data.items():
            ws.cell(row=row, column=1, value=field)
            ws.cell(row=row, column=2, value=self._format_value(value))
            row += 1

        self._auto_fit_columns(ws)
        filename = f"extraction_{extraction.document_id}_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
        filepath = self.output_dir / filename
        wb.save(str(filepath))
        logger.info(f"Excel exported: {filepath}")
        return str(filepath)

    def export_batch(self, extractions: list) -> str:
        """Export multiple extractions to a single Excel file."""
        wb = Workbook()
        wb.remove(wb.active)

        for ext in extractions:
            ws = wb.create_sheet(title=f"Doc {ext.document_id}")
            data = ext.extracted_data
            self._write_header(ws, ["Field", "Value"])
            row = 2
            for field, value in data.items():
                ws.cell(row=row, column=1, value=field)
                ws.cell(row=row, column=2, value=self._format_value(value))
                row += 1
            self._auto_fit_columns(ws)

        filename = f"batch_extraction_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
        filepath = self.output_dir / filename
        wb.save(str(filepath))
        logger.info(f"Batch Excel exported: {filepath}")
        return str(filepath)

    def _write_header(self, ws, headers: list[str]) -> None:
        """Write formatted header row."""
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.fill = self.HEADER_FILL
            cell.font = self.HEADER_FONT
            cell.alignment = Alignment(horizontal="center")
            cell.border = self.BORDER

    def _format_value(self, value: Any) -> str:
        """Format a value for Excel output."""
        if isinstance(value, list):
            return "; ".join(str(v) for v in value)
        if isinstance(value, dict):
            return str(value)
        return str(value) if value is not None else ""

    def _auto_fit_columns(self, ws) -> None:
        """Auto-fit column widths."""
        for col in ws.columns:
            max_length = 0
            col_letter = col[0].column_letter
            for cell in col:
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = min(max_length + 2, 60)
