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
    "synthetic_maple_prose.pdf": [
        ["Synthetic Maple Trial", "Entity: Maple Trial", "Study ID: SYN-MAPLE",
         "The Maple Trial enrolled 29 participants."],
        ["Synthetic Maple Trial — Results", "Reported score change: +2 points"],
    ],
    "synthetic_cobalt_project.pdf": [
        ["Synthetic Cobalt Project", "Entity: Cobalt", "Project ID: SYN-COBALT", "Start date: 2025-02-10",
         "Duration: 18 months", "Budget: $2.4 million"],
        ["Synthetic Cobalt Project — Procurement", "Unit price | $120 per item"],
    ],
    "synthetic_silver_project.pdf": [
        ["Synthetic Silver Project", "Entity: Silver", "Project ID: SYN-SILVER",
         "The Silver Project began on 2025-03-15 and is scheduled to run for 24 months."],
        ["Synthetic Silver Project — Finance", "Budget | $2.8 million", "Cost per unit | $140 per item"],
    ],
    "synthetic_amber_parcel.pdf": [
        ["Synthetic Amber Parcel", "Entity: Amber", "Parcel ID: SYN-AMBER", "Land area: 8 acres"],
        ["Synthetic Amber Parcel — Survey", "Supported area units | acres, hectares",
         "Survey confidence | 90 percent"],
    ],
    "synthetic_rose_parcel.pdf": [
        ["Synthetic Rose Parcel", "Entity: Rose", "Parcel ID: SYN-ROSE",
         "The Rose parcel's site size is 2 hectares."],
        ["Synthetic Rose Parcel — Survey", "Land area | 2 hectares",
         "Supported area units | hectares, acres"],
    ],
    "synthetic_copper_validation.pdf": [
        ["Synthetic Copper Validation", "Entity: Copper", "Validation ID: SYN-COPPER",
         "Performance threshold | 80 percent", "Pass rate | 80 percent",
         "Completion rate | 82 percent", "Measurement period | 30 days",
         "Median response time | 250 milliseconds"],
        ["Synthetic Copper Validation — Notes", "Observed throughput was 120 items per minute."],
    ],
    "synthetic_lilac_validation.pdf": [
        ["Synthetic Lilac Validation", "Entity: Lilac", "Validation ID: SYN-LILAC",
         "The required performance threshold was 85 percent. The completion rate was 90 percent."],
        ["Synthetic Lilac Validation — Measurements", "Measurement period: 45 days",
         "Median response time: 220 milliseconds"],
    ],
    "synthetic_slate_listing_guide.pdf": [
        ["Synthetic Slate Listing Guide", "Entity: Slate", "Guide ID: SYN-SLATE",
         "Listing submission methods: owner portal and broker email."],
        ["Synthetic Slate Listing Guide — Area Units",
         "Supported land-area units: acres and hectares."],
    ],
}


def create_fixture(path: Path, pages: list[list[str]]) -> None:
    if path.exists():
        existing = fitz.open(path)
        def normalize(value: str) -> str:
            # PyMuPDF extracts the fixture font's em dash as a middle dot on
            # this Windows build; account for that stable extraction mapping.
            return " ".join(value.replace("—", "·").split()).casefold()

        actual_pages = [normalize(page.get_text()) for page in existing]
        marked = all(
            "synthetic fictional evaluation fixture" in page_text
            and "not real research" in page_text
            for page_text in actual_pages
        )
        def line_matches(page_text: str, line: str) -> bool:
            parts = line.split(" | ", 1)
            expected = parts if len(parts) == 2 else [line]
            return all(normalize(part) in page_text for part in expected)

        matches = len(actual_pages) == len(pages) and all(
            line_matches(actual_pages[page_num], line)
            for page_num, lines in enumerate(pages)
            for line in lines
        )
        existing.close()
        if not marked:
            raise FileExistsError(f"Refusing to overwrite a PDF without the synthetic marker: {path}")
        if matches:
            return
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
