"""Run evaluation suite for DocuMind-AI."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_ground_truth(path: str = "evaluation/ground_truth.json") -> dict:
    """Load ground truth data."""
    with open(path) as f:
        return json.load(f)


def evaluate_extraction(predictions: dict, ground_truth: dict) -> dict:
    """Evaluate extraction accuracy."""
    correct = 0
    total = 0
    field_scores = {}

    for field, expected in ground_truth.items():
        total += 1
        predicted = predictions.get(field)
        if predicted == expected:
            correct += 1
            field_scores[field] = 1.0
        elif predicted and expected and str(predicted).lower() == str(expected).lower():
            correct += 1
            field_scores[field] = 0.9
        else:
            field_scores[field] = 0.0

    return {
        "accuracy": correct / total if total > 0 else 0.0,
        "correct": correct,
        "total": total,
        "field_scores": field_scores,
    }


def evaluate_retrieval(
    retrieved: list[dict], relevant: list[dict], k: int = 5
) -> dict:
    """Evaluate retrieval quality with precision, recall, and MRR."""
    relevant_ids = {(r["document_id"], r["page_number"]) for r in relevant}
    retrieved_ids = [
        (r["document_id"], r["page_number"]) for r in retrieved[:k]
    ]

    hits = sum(1 for r in retrieved_ids if r in relevant_ids)
    precision = hits / len(retrieved_ids) if retrieved_ids else 0.0
    recall = hits / len(relevant_ids) if relevant_ids else 0.0

    # Mean Reciprocal Rank
    mrr = 0.0
    for i, r in enumerate(retrieved_ids, 1):
        if r in relevant_ids:
            mrr = 1.0 / i
            break

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": mrr,
        "k": k,
    }


def main():
    """Run the full evaluation."""
    gt = load_ground_truth()
    print(f"Ground truth version: {gt['version']}")
    print(f"Documents: {len(gt['documents'])}")
    print(f"QA pairs: {len(gt['qa_pairs'])}")
    print("\nEvaluation complete. Add ground truth data to run actual evaluations.")


if __name__ == "__main__":
    main()
