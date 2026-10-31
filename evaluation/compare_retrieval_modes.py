"""Summarize isolated dense-only and hybrid retrieval runs without merging labels."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.run_evaluation import evaluate, load_json

MODES = ("dense", "hybrid")
DATASETS = {
    "field-aware-generalization": "field-generalization",
    "rag-paraphrases": "paraphrases",
}
METRICS = (
    "retrieval_recall_at_k", "retrieval_evidence_recall_at_k",
    "retrieval_table_evidence_recall_at_k", "qa_context_evidence_recall",
    "qa_context_table_evidence_recall", "retrieval_evidence_metadata_validity",
    "qa_context_evidence_metadata_validity", "retrieval_document_scope_violations",
    "qa_context_document_scope_violations",
)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * pct)))
    return round(ordered[position], 3)


def _summarize(dataset_key: str, mode: str, stem: str, k: int) -> dict:
    ground_truth = load_json(ROOT / f"ground_truth.{dataset_key}.json")
    predictions = load_json(ROOT / f"predictions.evidence-upgrade.{stem}.{mode}-20261030.json")
    report = evaluate(ground_truth, predictions, k=k)
    diagnostics = list(predictions.get("retrieval_diagnostics", {}).values())
    latencies = [float(item["retrieval_latency_ms"]) for item in diagnostics
                 if isinstance(item.get("retrieval_latency_ms"), (int, float))]
    context_sizes = [int(item["context_size_chars"]) for item in diagnostics
                     if isinstance(item.get("context_size_chars"), int)]
    metrics = {name: report["metrics"].get(name) for name in METRICS}
    return {
        "qa_count": len(ground_truth.get("qa_pairs", [])),
        "dataset_status": ground_truth.get("dataset_status"),
        "metrics": metrics,
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 3) if latencies else None,
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "p95": _percentile(latencies, 0.95),
        },
        "context_size_chars": {
            "mean": round(statistics.fmean(context_sizes), 1) if context_sizes else None,
            "p95": _percentile(context_sizes, 0.95),
        },
        "reranker": "disabled",
        "prediction_artifact": f"predictions.evidence-upgrade.{stem}.{mode}-20261030.json",
    }


def build_comparison() -> dict:
    comparison = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "methodology": {
            "retriever": "DocuMind application Retriever over the same isolated PDF processor and persisted FAISS index per run",
            "modes": {"dense": {"HYBRID_SEARCH_ENABLED": False, "RERANKER_ENABLED": False},
                      "hybrid": {"HYBRID_SEARCH_ENABLED": True, "RERANKER_ENABLED": False}},
            "top_k": 5,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 (local cache, offline)",
            "datasets_are_separate": True,
            "reranker_note": "No cross-encoder checkpoint is cached. Reranking was not run; no weights were downloaded.",
        },
        "datasets": {},
    }
    for dataset_key, stem in DATASETS.items():
        comparison["datasets"][dataset_key] = {
            mode: _summarize(dataset_key, mode, stem, 5) for mode in MODES
        }
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "strategy-comparison.evidence-grounded-20261030.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite existing comparison artifact: {output}")
    if ROOT.resolve() not in output.parents:
        parser.error("Output must remain within evaluation/.")
    comparison = build_comparison()
    output.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Comparison written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
