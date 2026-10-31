"""Generate synthetic retrieval predictions through DocuMind's real retriever.

The command creates an isolated temporary SQLite database, copies only the
labeled evaluation fixtures into its temporary upload directory, runs
the application PDF processor and indexer, then queries the persisted FAISS
metadata through ``Retriever``. Model loading is local-only; this command never
downloads models or calls Groq.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
GROUND_TRUTH = EVALUATION_DIR / "ground_truth.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "predictions.retrieval.json"
GENERATOR_ID = "evaluation.generate_retrieval_predictions"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.run_evaluation import evaluate, load_json, print_report, validate_ground_truth


class RetrievalEvaluationError(RuntimeError):
    """Raised when a genuine retrieval run cannot produce valid evidence rows."""


def _document_id_to_filename(index_metadata: list[dict[str, Any]]) -> dict[int, str]:
    if not index_metadata:
        raise RetrievalEvaluationError("The isolated FAISS index is empty; no retrieval predictions were generated.")
    mapping: dict[int, str] = {}
    for position, chunk in enumerate(index_metadata):
        if not isinstance(chunk, dict):
            raise RetrievalEvaluationError(f"Persisted index metadata row {position} is not an object.")
        document_id = chunk.get("document_id")
        filename = chunk.get("filename")
        if type(document_id) is not int or not isinstance(filename, str) or not filename:
            raise RetrievalEvaluationError(
                f"Persisted index metadata row {position} lacks a valid document_id or filename."
            )
        previous = mapping.setdefault(document_id, filename)
        if previous != filename:
            raise RetrievalEvaluationError(
                f"Persisted metadata maps document {document_id} to multiple filenames."
            )
    return mapping


def collect_retrieval_predictions(
    ground_truth: dict,
    retriever,
    index_metadata: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Backwards-compatible wrapper returning ranked top-k results only."""
    retrieval, _ = collect_retrieval_outputs(
        ground_truth, retriever, index_metadata, top_k=top_k
    )
    return retrieval


def collect_retrieval_outputs(
    ground_truth: dict,
    retriever,
    index_metadata: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Collect top-k results and the field-expanded evidence passed to QA.

    This intentionally reads only each QA question and its allowed document
    keys. It never reads expected answers or expected evidence while producing
    either prediction.
    """
    from app.rag.retriever import expand_comparison_table_evidence

    if top_k < 1:
        raise RetrievalEvaluationError("top_k must be at least 1.")
    id_to_filename = _document_id_to_filename(index_metadata)
    filename_to_id = {filename: document_id for document_id, filename in id_to_filename.items()}
    duplicate_filenames = len(filename_to_id) != len(id_to_filename)
    if duplicate_filenames:
        raise RetrievalEvaluationError("Persisted index metadata contains duplicate document filenames.")

    benchmark_keys = {doc["document_key"] for doc in ground_truth["documents"]}
    missing = benchmark_keys - filename_to_id.keys()
    if missing:
        raise RetrievalEvaluationError(
            "The isolated index is missing benchmark documents: " + ", ".join(sorted(missing))
        )

    predictions: dict[str, list[dict[str, Any]]] = {}
    qa_evidence: dict[str, list[dict[str, Any]]] = {}
    diagnostics: dict[str, dict[str, float | int]] = {}

    def to_row(result: dict[str, Any], qa_id: str, rank: int | None = None) -> dict[str, Any]:
        document_id = result.get("document_id")
        page_number = result.get("page_number")
        if type(document_id) is not int or document_id not in id_to_filename:
            raise RetrievalEvaluationError(
                f"Retriever returned an unknown or malformed document_id for query {qa_id}."
            )
        if document_id not in allowed_ids:
            raise RetrievalEvaluationError(
                f"Retriever returned a document outside query {qa_id}'s selected documents."
            )
        if type(page_number) is not int or page_number < 1:
            raise RetrievalEvaluationError(
                f"Retriever returned an invalid page number for query {qa_id}."
            )
        persisted_filename = id_to_filename[document_id]
        if result.get("filename") not in (None, persisted_filename):
            raise RetrievalEvaluationError(
                f"Retriever filename disagrees with persisted metadata for document {document_id}."
            )
        row: dict[str, Any] = {
            "document_key": persisted_filename,
            "page_number": page_number,
        }
        if rank is not None:
            row["rank"] = rank
        for key in ("chunk_id", "source_type", "score"):
            if key in result:
                row[key] = result[key]
        if isinstance(result.get("text"), str):
            row["evidence_text"] = result["text"]
        return row

    for qa in ground_truth["qa_pairs"]:
        allowed_ids = [filename_to_id[key] for key in qa["document_keys"]]
        query_started = time.perf_counter()
        retrieval_started = query_started
        try:
            results = retriever.retrieve(
                query=qa["question"], top_k=top_k, document_ids=allowed_ids
            )
        except Exception as exc:
            raise RetrievalEvaluationError(
                f"Retriever failed for query {qa['id']} ({type(exc).__name__})."
            ) from exc
        if not isinstance(results, list):
            raise RetrievalEvaluationError(f"Retriever returned a non-list result for query {qa['id']}.")
        retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000, 3)

        rows: list[dict[str, Any]] = []
        for rank, result in enumerate(results, start=1):
            if not isinstance(result, dict):
                raise RetrievalEvaluationError(
                    f"Retriever returned a malformed result for query {qa['id']} at rank {rank}."
                )
            try:
                rows.append(to_row(result, qa["id"], rank))
            except RetrievalEvaluationError as exc:
                raise RetrievalEvaluationError(f"{exc} at rank {rank}.") from exc
        predictions[qa["id"]] = rows

        expanded = expand_comparison_table_evidence(
            retriever, qa["question"], results
        )
        context_rows: list[dict[str, Any]] = []
        for result in expanded:
            if not isinstance(result, dict):
                raise RetrievalEvaluationError(
                    f"Expanded evidence is malformed for query {qa['id']}."
                )
            context_rows.append(to_row(result, qa["id"]))
        qa_evidence[qa["id"]] = context_rows
        diagnostics[qa["id"]] = {
            "retrieval_latency_ms": retrieval_ms,
            "context_preparation_latency_ms": round((time.perf_counter() - query_started) * 1000, 3),
            "context_size_chars": sum(len(row.get("evidence_text", "")) for row in context_rows),
            "result_count": len(rows),
            "context_count": len(context_rows),
        }
    retriever._evaluation_diagnostics = diagnostics
    return predictions, qa_evidence


def make_prediction_document(
    retrieval: dict[str, list[dict[str, Any]]], *, top_k: int,
    qa_evidence: dict[str, list[dict[str, Any]]] | None = None,
    diagnostics: dict[str, dict[str, float | int]] | None = None,
) -> dict:
    """Wrap retrieval output in the evaluator's existing prediction format."""
    unavailable = {"available": False, "reason": "This retrieval-only run did not execute this component."}
    result = {
        "extractions": {},
        "provenance": {},
        "retrieval": retrieval,
        "citations": {},
        "conflicts": {},
        "component_status": {
            "extractions": unavailable,
            "provenance": unavailable,
            "retrieval": {"available": True, "method": "DocuMind Retriever over persisted FAISS index"},
            "citations": unavailable,
            "conflicts": unavailable,
        },
        "run_metadata": {
            "generator": GENERATOR_ID,
            "kind": "synthetic_retrieval_only",
            "top_k": top_k,
            "scope": "Actual application PDF processor, indexer, persisted FAISS metadata, and Retriever; no Groq generation.",
        },
    }
    if qa_evidence is not None:
        result["retrieval_evidence_schema"] = 1
        result["qa_evidence"] = qa_evidence
    if diagnostics:
        result["retrieval_diagnostics"] = diagnostics
    return result


def _prepare_work_dir(path: Path | None) -> Path:
    if path is None:
        return Path(tempfile.mkdtemp(prefix="documind-synthetic-rag-"))
    resolved = path.resolve()
    private_data_root = (PROJECT_ROOT / "data").resolve()
    if resolved == private_data_root or private_data_root in resolved.parents:
        raise RetrievalEvaluationError("The work directory cannot be inside the normal data/ directory.")
    if resolved == PROJECT_ROOT or PROJECT_ROOT in resolved.parents:
        raise RetrievalEvaluationError("The work directory must be outside the repository.")
    if resolved.exists() and any(resolved.iterdir()):
        raise RetrievalEvaluationError(f"Refusing to use a non-empty work directory: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _configure_isolated_paths(work_dir: Path) -> None:
    """Override all app persistence paths before importing app settings/session."""
    upload_dir = work_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "processed").mkdir(exist_ok=True)
    (work_dir / "exports").mkdir(exist_ok=True)
    db_path = (work_dir / "synthetic.sqlite").as_posix()
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_path}"
    os.environ["UPLOAD_DIR"] = str(upload_dir)
    os.environ["PROCESSED_DIR"] = str(work_dir / "processed")
    os.environ["VECTOR_INDEX_DIR"] = str(work_dir / "vector_index")
    os.environ["EXPORT_DIR"] = str(work_dir / "exports")
    os.environ["DEBUG"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _validate_isolated_configuration(settings, engine, work_dir: Path) -> None:
    """Fail closed unless both cached app settings and the engine are isolated."""
    from sqlalchemy.engine import make_url

    root = work_dir.resolve()
    expected_db = (root / "synthetic.sqlite").resolve()
    for configured_url in (settings.DATABASE_URL, str(engine.url)):
        url = make_url(configured_url)
        if url.get_backend_name() != "sqlite" or not url.database:
            raise RetrievalEvaluationError("Isolated evaluation requires a file-backed SQLite database.")
        configured_db = Path(url.database).resolve()
        if configured_db != expected_db or not configured_db.is_relative_to(root):
            raise RetrievalEvaluationError("Database configuration escaped the isolated work directory.")
    for configured in (settings.UPLOAD_DIR, settings.PROCESSED_DIR, settings.VECTOR_INDEX_DIR, settings.EXPORT_DIR):
        resolved = Path(configured).resolve()
        if not resolved.is_relative_to(root):
            raise RetrievalEvaluationError("Application storage configuration escaped the isolated work directory.")


async def _build_isolated_index(work_dir: Path, ground_truth: dict):
    """Process only labeled fixture PDFs, then persist and reload the app index."""
    _configure_isolated_paths(work_dir)

    # These imports must follow environment isolation because the app creates
    # its Settings and database engine during module import.
    from app.config import settings
    from app.database.repositories import DocumentRepository
    from app.database.session import engine, get_session, init_db
    from app.rag.embeddings import EmbeddingModel
    from app.rag.indexer import DocumentIndexer
    from app.rag.retriever import Retriever
    from app.rag.vector_store import VectorStore
    from app.services.document_processor import DocumentProcessor
    _validate_isolated_configuration(settings, engine, work_dir)

    # The model is deliberately local-only. A missing cache produces an error;
    # it cannot fall back to a network download.
    try:
        embedding_model = EmbeddingModel(local_files_only=True)
        embedding_model.dimension  # initialize before reading/copying fixtures
    except Exception as exc:
        raise RetrievalEvaluationError(
            "Configured Sentence Transformers model is unavailable locally. "
            "Initialize it explicitly using the documented command; no download was attempted."
        ) from exc

    await init_db()
    processor = DocumentProcessor(upload_dir=settings.UPLOAD_DIR)
    id_to_source_key: dict[int, str] = {}
    try:
        async with get_session() as db:
            repository = DocumentRepository(db)
            for item in ground_truth["documents"]:
                key = item["document_key"]
                relative = Path(item["source_pdf"])
                source = (EVALUATION_DIR / relative).resolve()
                if EVALUATION_DIR.resolve() not in source.parents or not source.is_file():
                    raise RetrievalEvaluationError(f"Missing or unsafe synthetic PDF source: {item['source_pdf']}")
                target = (settings.UPLOAD_DIR / key).resolve()
                if not target.is_relative_to(settings.UPLOAD_DIR.resolve()):
                    raise RetrievalEvaluationError(f"Unsafe fixture filename: {key}")
                shutil.copyfile(source, target)
                document = await repository.create_document(
                    filename=key, file_path=str(target), file_size=target.stat().st_size
                )
                id_to_source_key[document.id] = key
                processed = await processor.process_document(db, document.id)
                if processed.status != "completed":
                    raise RetrievalEvaluationError(
                        f"Synthetic document processing failed for {key}; retrieval index was not built."
                    )

            vector_store = VectorStore(
                index_dir=str(settings.VECTOR_INDEX_DIR), embedding_model=embedding_model
            )
            await DocumentIndexer(vector_store).rebuild(db)
    finally:
        await engine.dispose()

    # Verify the saved index and use only its persisted metadata for ID mapping.
    persisted_store = VectorStore(
        index_dir=str(settings.VECTOR_INDEX_DIR), embedding_model=embedding_model
    )
    if not persisted_store.load():
        raise RetrievalEvaluationError("The isolated persisted FAISS index could not be reloaded.")
    indexed_filenames = {chunk.get("filename") for chunk in persisted_store.metadata}
    expected_filenames = {item["document_key"] for item in ground_truth["documents"]}
    if indexed_filenames != expected_filenames:
        raise RetrievalEvaluationError(
            "The isolated index does not contain exactly the labeled benchmark PDFs."
        )
    return Retriever(persisted_store), persisted_store.metadata


def generate_retrieval_predictions(
    *, ground_truth_path: Path = GROUND_TRUTH, output_path: Path = DEFAULT_OUTPUT,
    work_dir: Path | None = None, top_k: int = 5,
) -> tuple[dict, Path]:
    labels = load_json(ground_truth_path)
    validate_ground_truth(labels, require_sources=True)
    output = output_path.resolve()
    if EVALUATION_DIR.resolve() not in output.parents:
        raise RetrievalEvaluationError("Prediction output must stay inside evaluation/.")
    if output.exists():
        try:
            previous = load_json(output)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise RetrievalEvaluationError(f"Refusing to overwrite unrecognized output: {output}") from exc
        if previous.get("run_metadata", {}).get("generator") != GENERATOR_ID:
            raise RetrievalEvaluationError(f"Refusing to overwrite a file not generated by this command: {output}")

    isolated_dir = _prepare_work_dir(work_dir)
    try:
        retriever, persisted_metadata = asyncio.run(_build_isolated_index(isolated_dir, labels))
        retrieval, qa_evidence = collect_retrieval_outputs(
            labels, retriever, persisted_metadata, top_k=top_k
        )
        predictions = make_prediction_document(
            retrieval, qa_evidence=qa_evidence, top_k=top_k,
            diagnostics=getattr(retriever, "_evaluation_diagnostics", None),
        )
        output.write_text(
            json.dumps(predictions, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return predictions, isolated_dir
    except RetrievalEvaluationError:
        raise
    except Exception as exc:
        raise RetrievalEvaluationError(
            f"Isolated retrieval evaluation failed ({type(exc).__name__})."
        ) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--work-dir", type=Path, help="Optional new or empty directory outside the repository.")
    parser.add_argument("-k", type=int, default=5, help="Retrieved chunk cutoff (default: 5).")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")
    try:
        predictions, isolated_dir = generate_retrieval_predictions(
            ground_truth_path=args.ground_truth, output_path=args.output,
            work_dir=args.work_dir, top_k=args.k,
        )
        report = evaluate(load_json(args.ground_truth), predictions, k=args.k)
    except (OSError, ValueError, RetrievalEvaluationError) as exc:
        parser.error(str(exc))
    print(f"Retrieval predictions: {args.output.resolve()}")
    print(f"Isolated database and FAISS index: {isolated_dir}")
    metric = report["metrics"]["retrieval_recall_at_k"]
    print(
        f"Retrieval recall@{args.k}: {metric['numerator']}/{metric['denominator']} "
        f"[{metric['status']}]; missing evidence predictions: {metric['missing_predictions']}; "
        f"invalid retrieval rows: {metric.get('invalid_predictions', 0)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
