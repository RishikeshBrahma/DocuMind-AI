"""Generate answer and citation predictions through QAChain and Groq.

This model-backed command is deliberately separate from retrieval-only
evaluation. It requires ``--allow-groq`` and a configured GROQ_API_KEY. The key
is never printed or copied into the prediction/report. Its index and database
are the isolated synthetic-only temporary artifacts used by the retrieval
evaluation builder, and model loading remains local-only.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
GROUND_TRUTH = EVALUATION_DIR / "ground_truth.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "predictions.qa.json"
GENERATOR_ID = "evaluation.generate_qa_predictions"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.generate_retrieval_predictions import (
    RetrievalEvaluationError,
    _build_isolated_index,
    _configure_isolated_paths,
    _document_id_to_filename,
    _prepare_work_dir,
)
from evaluation.run_evaluation import evaluate, load_json, print_report, validate_ground_truth


class RecordingRetriever:
    """Record the exact passages QAChain uses, while delegating all retrieval."""

    def __init__(self, retriever):
        self.delegate = retriever
        self.last_results: list[dict] = []
        self.last_context_passages: list[dict] = []

    async def retrieve(self, *, query: str, top_k: int = 5, document_ids=None,
                       min_score: float = 0.0, workspace_ids=None):
        results = self.delegate.retrieve(
            query=query, top_k=top_k, document_ids=document_ids, min_score=min_score,
            workspace_ids=workspace_ids,
        )
        if inspect.isawaitable(results):
            results = await results
        self.last_results = results
        self.last_context_passages = []
        return self.last_results

    async def retrieve_table_evidence(self, field, document_ids, source_pages=None):
        """Preserve the delegate's narrow table lookup capability for QAChain."""
        lookup = getattr(self.delegate, "retrieve_table_evidence", None)
        if not callable(lookup):
            return []
        chunks = lookup(field, document_ids, source_pages=source_pages)
        if inspect.isawaitable(chunks):
            chunks = await chunks
        return chunks

    def format_context(self, passages: list[dict]) -> str:
        self.last_context_passages = passages
        return self.delegate.format_context(passages)


async def collect_qa_predictions(
    ground_truth: dict,
    qa_chain,
    id_to_filename: dict[int, str],
    *,
    top_k: int = 5,
) -> tuple[
    dict[str, Any],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    """Run QAChain on benchmark questions, using labels only for query scope."""
    filename_to_id = {filename: document_id for document_id, filename in id_to_filename.items()}
    if len(filename_to_id) != len(id_to_filename):
        raise RetrievalEvaluationError("Persisted index metadata contains duplicate document filenames.")
    answers: dict[str, Any] = {}
    citations: dict[str, list[dict[str, Any]]] = {}
    retrieval: dict[str, list[dict[str, Any]]] = {}
    qa_evidence: dict[str, list[dict[str, Any]]] = {}

    def serialize_passages(passages, allowed_ids, *, include_rank=False):
        rows = []
        for rank, passage in enumerate(passages or [], start=1):
            if not isinstance(passage, dict):
                rows.append({"invalid_evidence_row": True})
                continue
            document_id = passage.get("document_id")
            page_number = passage.get("page_number")
            valid_reference = (
                type(document_id) is int
                and document_id in id_to_filename
                and document_id in allowed_ids
                and type(page_number) is int
                and page_number >= 1
            )
            if not valid_reference:
                row = {"document_key": None, "page_number": page_number}
            else:
                row = {
                    "document_key": id_to_filename[document_id],
                    "page_number": page_number,
                }
            if include_rank:
                row["rank"] = rank
            if valid_reference:
                for name in ("chunk_id", "source_type", "score"):
                    if name in passage:
                        row[name] = passage[name]
                if isinstance(passage.get("text"), str):
                    row["evidence_text"] = passage["text"]
            rows.append(row)
        return rows

    recorder = qa_chain.retriever
    for qa in ground_truth["qa_pairs"]:
        missing = [key for key in qa["document_keys"] if key not in filename_to_id]
        if missing:
            raise RetrievalEvaluationError(
                f"QA query {qa['id']} references documents missing from the isolated index."
            )
        allowed_ids = [filename_to_id[key] for key in qa["document_keys"]]
        try:
            response = await qa_chain.answer(
                question=qa["question"], document_ids=allowed_ids, top_k=top_k
            )
        except Exception as exc:
            raise RetrievalEvaluationError(
                f"QAChain failed for query {qa['id']} ({type(exc).__name__})."
            ) from exc
        answers[qa["id"]] = response.get("answer") if isinstance(response, dict) else None

        retrieval[qa["id"]] = serialize_passages(
            recorder.last_results, allowed_ids, include_rank=True
        )
        qa_evidence[qa["id"]] = serialize_passages(
            getattr(recorder, "last_context_passages", []), allowed_ids
        )

        citation_rows = []
        raw_citations = response.get("citations") if isinstance(response, dict) else None
        if not isinstance(raw_citations, list):
            citations[qa["id"]] = [{"invalid_citation_output": True}]
            continue
        for citation in raw_citations:
            if not isinstance(citation, dict):
                citation_rows.append(citation)
                continue
            document_id = citation.get("document_id")
            page_number = citation.get("page_number")
            if type(document_id) is not int or document_id not in id_to_filename:
                citation_rows.append({"document_id": document_id, "page_number": page_number})
            else:
                citation_rows.append({
                    "document_key": id_to_filename[document_id],
                    "page_number": page_number,
                })
        citations[qa["id"]] = citation_rows
    return answers, citations, retrieval, qa_evidence


def make_prediction_document(
    answers: dict,
    citations: dict,
    retrieval: dict,
    qa_evidence: dict,
    *,
    top_k: int,
) -> dict:
    not_run = {"available": False, "reason": "This QA evaluation did not execute this component."}
    return {
        "extractions": {},
        "provenance": {},
        "answers": answers,
        "retrieval": retrieval,
        "qa_evidence": qa_evidence,
        "retrieval_evidence_schema": 1,
        "citations": citations,
        "conflicts": {},
        "component_status": {
            "extractions": not_run,
            "provenance": not_run,
            "answers": {"available": True, "method": "DocuMind QAChain with configured Groq client"},
            "retrieval": {"available": True, "method": "DocuMind Retriever passages captured from QAChain"},
            "citations": {"available": True, "method": "DocuMind CitationExtractor outputs mapped through persisted index metadata"},
            "conflicts": not_run,
        },
        "run_metadata": {
            "generator": GENERATOR_ID,
            "kind": "synthetic_groq_qa_evaluation",
            "top_k": top_k,
            "scope": "Actual QAChain, configured Groq client, and isolated synthetic-only FAISS index; ranked retrieval and final QA context are recorded separately.",
        },
    }


def _prepare_qa_environment(work_dir: Path, *, dotenv_path: Path | None = None) -> None:
    """Load provider configuration, then override persistence paths before app imports."""
    from dotenv import load_dotenv

    env_file = (dotenv_path or (PROJECT_ROOT / ".env")).resolve()
    if env_file.is_file():
        # The application's BaseSettings reads .env as well. Load it explicitly
        # first so the provider key remains available, then install isolated
        # path variables at higher process-environment precedence.
        load_dotenv(dotenv_path=env_file, override=True)
    _configure_isolated_paths(work_dir)


def generate_qa_predictions(
    *, ground_truth_path: Path = GROUND_TRUTH, output_path: Path = DEFAULT_OUTPUT,
    work_dir: Path | None = None, top_k: int = 5, allow_groq: bool = False,
    qa_chain_factory=None,
) -> tuple[dict, Path]:
    if not allow_groq and qa_chain_factory is None:
        raise RetrievalEvaluationError("Pass --allow-groq to enable explicit model-backed evaluation.")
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
    _prepare_qa_environment(isolated_dir)

    # These imports must happen only after dotenv values have been loaded and
    # isolated database/storage paths have been set. Settings and the engine
    # are module singletons and otherwise retain the project .env database URL.
    from app.config import settings
    if qa_chain_factory is None and not settings.GROQ_API_KEY:
        raise RetrievalEvaluationError("Groq is not configured; no provider call was made.")

    retriever, metadata = asyncio.run(_build_isolated_index(isolated_dir, labels))
    id_to_filename = _document_id_to_filename(metadata)
    if qa_chain_factory is None:
        from app.rag.qa_chain import QAChain
        qa_chain_factory = QAChain
    recording_retriever = RecordingRetriever(retriever)
    qa_chain = qa_chain_factory(recording_retriever)
    try:
        answers, citations, retrieval, qa_evidence = asyncio.run(
            collect_qa_predictions(labels, qa_chain, id_to_filename, top_k=top_k)
        )
    except RetrievalEvaluationError:
        raise
    predictions = make_prediction_document(
        answers, citations, retrieval, qa_evidence, top_k=top_k
    )
    output.write_text(json.dumps(predictions, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return predictions, isolated_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--work-dir", type=Path, help="Optional new or empty directory outside the repository.")
    parser.add_argument("-k", type=int, default=5, help="Evidence passages supplied to QAChain.")
    parser.add_argument("--allow-groq", action="store_true", help="Explicitly enable provider requests (three QA calls).")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("-k must be at least 1")
    try:
        predictions, isolated_dir = generate_qa_predictions(
            ground_truth_path=args.ground_truth, output_path=args.output,
            work_dir=args.work_dir, top_k=args.k, allow_groq=args.allow_groq,
        )
        report = evaluate(load_json(args.ground_truth), predictions, k=args.k)
    except (OSError, ValueError, RetrievalEvaluationError) as exc:
        parser.error(str(exc))
    print(f"QA predictions: {args.output.resolve()}")
    print(f"Isolated database and FAISS index: {isolated_dir}")
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
