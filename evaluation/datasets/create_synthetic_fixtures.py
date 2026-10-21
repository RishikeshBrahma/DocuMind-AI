"""Create the explicitly fictional, reproducible DocuMind evaluation PDFs."""
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
MARKER = "SYNTHETIC FICTIONAL EVALUATION FIXTURE [NOT REAL RESEARCH]"

FIXTURES = {
    "synthetic_cedar_a.pdf": [
        ["Synthetic Cedar Trial A", "Entity: Cedar Trial", "Study ID: SYN-CEDAR-A", "Enrollment | 40"],
        ["Synthetic Cedar Trial A — Results", "Reported score change: +3 points", "Limitations: not reported"],
    ],
    "synthetic_cedar_b.pdf": [
        ["Synthetic Cedar Trial B", "Entity: Cedar Trial", "Study ID: SYN-CEDAR-B", "Enrollment | 44"],
        ["Synthetic Cedar Trial B — Results", "Reported score change: +4 points", "Limitations: not reported"],
    ],
    "synthetic_birch.pdf": [
        ["Synthetic Birch Trial", "Entity: Birch Trial", "Study ID: SYN-BIRCH", "Enrollment | 44"],
        ["Synthetic Birch Trial — Results", "Reported score change: +4 points", "Limitations: not reported"],
    ],
}


def create_fixture(path: Path, pages: list[list[str]]) -> None:
    if path.exists():
        existing = fitz.open(path)
        marked = all(
            "SYNTHETIC FICTIONAL EVALUATION FIXTURE" in page.get_text()
            and "NOT REAL RESEARCH" in page.get_text()
            for page in existing
        )
        existing.close()
        if not marked:
            raise FileExistsError(f"Refusing to overwrite a PDF without the synthetic marker: {path}")
    document = fitz.open()
    for page_num, lines in enumerate(pages, start=1):
        page = document.new_page(width=612, height=792)
        page.insert_text((54, 40), MARKER, fontsize=9, color=(0.6, 0.1, 0.1))
        y = 100
        page.insert_text((54, y), lines[0], fontsize=17)
        y += 38
        for line in lines[1:]:
            if " | " in line:
                label, value = line.split(" | ", 1)
                # Draw a real header plus data row so the app's table extractor
                # preserves a semantically useful table, not just plain text.
                rect = fitz.Rect(54, y - 17, 410, y + 35)
                page.draw_rect(rect, color=(0, 0, 0), width=0.7)
                page.draw_line((240, y - 17), (240, y + 35), color=(0, 0, 0), width=0.7)
                page.draw_line((54, y + 9), (410, y + 9), color=(0, 0, 0), width=0.7)
                page.insert_text((60, y), "Field", fontsize=10)
                page.insert_text((246, y), "Value", fontsize=10)
                page.insert_text((60, y + 26), label, fontsize=11)
                page.insert_text((246, y + 26), value, fontsize=11)
                y += 52
            else:
                page.insert_text((54, y), line, fontsize=11)
                y += 30
        page.insert_text((54, 750), f"Synthetic fixture page {page_num}", fontsize=8)
    document.set_metadata({"title": path.stem, "author": "DocuMind synthetic benchmark"})
    document.save(path, garbage=4, deflate=True)
    document.close()


def main() -> None:
    for filename, pages in FIXTURES.items():
        create_fixture(HERE / filename, pages)
        print(f"Created/verified synthetic fixture: {filename}")


if __name__ == "__main__":
    main()
