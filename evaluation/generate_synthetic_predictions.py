"""Run offline application components on the synthetic PDFs and save outputs.

This is a deterministic component run, not a substitute for Groq extraction or
Sentence Transformer retrieval. It parses fixture text/table values locally,
then calls the application's evidence provenance builder and conflict detector.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai.evidence import build_provenance
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.table_extractor import TableExtractor
from app.validation.conflict_detector import ConflictDetector

EVALUATION_DIR = ROOT / "evaluation"
GROUND_TRUTH = EVALUATION_DIR / "ground_truth.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "predictions.synthetic.json"
GENERATOR_ID = "evaluation.generate_synthetic_predictions"


def _parsed_fixture(document_key: str, path: Path, document_id: int) -> tuple[dict, dict, dict]:
    """Use app PDF/table parsers, then decode the fixture's explicit values."""
    page_texts = PDFParser().extract_text(str(path))
    extracted_tables = TableExtractor().extract_tables(str(path))
    tables_by_page: dict[int, list[dict]] = {page_number: [] for page_number in page_texts}
    for table in extracted_tables:
        tables_by_page.setdefault(table["page"], []).append(table)
    table_extractor = TableExtractor()
    pages = []
    for page_number, text in page_texts.items():
        page_tables = tables_by_page.get(page_number, [])
        pages.append({
            "page_number": page_number,
            "text": text,
            "tables": page_tables,
            "table_text": table_extractor.tables_to_markdown(page_tables),
        })

    lines = [line.strip() for line in page_texts[1].splitlines() if line.strip()]
    title = next((line for line in lines if line.startswith("Synthetic ") and "Trial" in line), None)
    entity_line = next((line for line in lines if line.startswith("Entity:")), None)
    entity = entity_line.partition(":")[2].strip() if entity_line else None
    trial_id_line = next((line for line in lines if line.startswith("Study ID:")), None)
    trial_id = trial_id_line.partition(":")[2].strip() if trial_id_line else None
    enrollment = None
    for table in extracted_tables:
        for row in table.get("rows", []):
            if len(row) >= 2 and str(row[0]).strip().casefold() == "enrollment":
                enrollment = int(str(row[1]).strip())
    results_summary = next((
        line.strip() for line in page_texts.get(2, "").splitlines()
        if line.strip().startswith("Reported score change:")
    ), None)
    values = {
        "title": title,
        "entity": entity,
        "trial_id": trial_id,
        "enrollment": enrollment,
        "phase": None,
        "results_summary": results_summary,
    }
    document = SimpleNamespace(
        id=document_id,
        filename=document_key,
        metadata_json={"pages": pages},
        processed_text="\n\n".join(f"[Page {p['page_number']}]\n{p['text']}" for p in pages),
    )
    provenance = build_provenance(values, {}, document)
    extraction = SimpleNamespace(
        id=document_id,
        document_id=document_id,
        extracted_data=values,
        review_status="pending",
    )
    context = {"raw_extracted_data": values, "provenance": provenance}
    return values, provenance, {"document": document, "extraction": extraction, "context": context}


def generate_predictions(ground_truth_path: Path = GROUND_TRUTH) -> dict:
    labels = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    by_key = {}
    provenance_predictions = {}
    documents = {}
    contexts = {}
    extractions = []
    for document_id, item in enumerate(labels["documents"], start=1):
        source = (EVALUATION_DIR / item["source_pdf"]).resolve()
        if EVALUATION_DIR.resolve() not in source.parents or not source.is_file():
            raise ValueError(f"Missing or unsafe synthetic source: {item['source_pdf']}")
        values, provenance, records = _parsed_fixture(item["document_key"], source, document_id)
        by_key[item["document_key"]] = records
        documents[document_id] = records["document"]
        contexts[document_id] = records["context"]
        extractions.append(records["extraction"])
        provenance_predictions[item["document_key"]] = {
            field: {"page_number": data["page_number"], "verification_status": data["verification_status"]}
            for field, data in provenance.items()
        }

    detected = ConflictDetector().detect(extractions, documents=documents, contexts=contexts)
    detected_cases = []
    for prediction in detected:
        doc_pair = {claim["filename"] for claim in prediction["claims"]}
        detected_cases.append((prediction["field"], doc_pair))
    conflict_predictions = {}
    for case in labels.get("conflict_cases", []):
        case_docs = {claim["document_key"] for claim in case["claims"]}
        conflict_predictions[case["id"]] = any(
            field == case["field"] and docs == case_docs
            for field, docs in detected_cases
        )

    return {
        # The model-dependent extraction/retrieval/QA fields remain empty; the
        # status below prevents those missing outputs from becoming fake zeros.
        "extractions": {},
        "provenance": provenance_predictions,
        "retrieval": {},
        "citations": {},
        "conflicts": conflict_predictions,
        "component_status": {
            "extractions": {"available": False, "reason": "Groq API key is not configured; no provider call was made."},
            "provenance": {"available": True, "method": "App PDFParser + TableExtractor + build_provenance; deterministic fixture-value adapter."},
            "retrieval": {"available": False, "reason": "Configured Sentence Transformers model is not available locally; no model download was attempted."},
            "citations": {"available": False, "reason": "Retrieval and answer generation were unavailable; no citation outputs were fabricated."},
            "conflicts": {"available": True, "method": "App ConflictDetector on values decoded from parsed synthetic PDF text/tables."},
        },
        "run_metadata": {
            "generator": GENERATOR_ID,
            "kind": "synthetic_deterministic_component_run",
            "sources": sorted(by_key),
            "scope": "Component-level deterministic output. Does not measure Groq extraction or model-backed retrieval.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if EVALUATION_DIR.resolve() not in output.parents:
        parser.error("--output must stay inside evaluation/.")
    if output.exists():
        try:
            previous = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            parser.error(f"Refusing to overwrite an unrecognized file: {output}")
        if previous.get("run_metadata", {}).get("generator") != GENERATOR_ID:
            parser.error(f"Refusing to overwrite a file not generated by this script: {output}")
    predictions = generate_predictions()
    output.write_text(json.dumps(predictions, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote deterministic synthetic component predictions: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
