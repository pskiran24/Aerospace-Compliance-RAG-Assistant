
import json
import csv
from pathlib import Path

from src.config import settings
from src.retrieval.hybrid import hybrid_search
from src.retrieval.reranker import (
    model,
    detect_document_type,
    apply_document_type_boost,
)


ROOT = Path(__file__).resolve().parents[1]

QUERY_FILE = ROOT / "data" / "evaluation" / "retrieval_queries.json"
OUTPUT_DIR = ROOT / "data" / "evaluation" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_query(item):
    query_id = item["id"]
    question = item["question"]
    expected_type = item["expected_document_type"]

    print(f"\nEvaluating {query_id}: {question}")

    # 1. Hybrid retrieval
    candidates = hybrid_search(
        question,
        settings().candidates,
    )

    if not candidates:
        return {
            "query_id": query_id,
            "question": question,
            "expected_type": expected_type,
            "original_top5_type_accuracy": None,
            "adjusted_top5_type_accuracy": None,
            "original_first_match_rank": None,
            "adjusted_first_match_rank": None,
            "original_top5": [],
            "adjusted_top5": [],
        }

    # 2. CrossEncoder scoring
    scores = model().predict(
        [(question, doc["text"]) for doc in candidates]
    )

    original = [
        {
            **doc,
            "rerank_score": float(score),
        }
        for doc, score in zip(candidates, scores)
    ]

    original.sort(
        key=lambda doc: doc["rerank_score"],
        reverse=True,
    )

    # 3. Metadata adjustment
    detected_type = detect_document_type(question)

    adjusted = apply_document_type_boost(
        original,
        detected_type,
    )

    # 4. Top-five results
    original_top5 = original[:5]
    adjusted_top5 = adjusted[:5]

    # 5. Calculate type accuracy
    if expected_type:
        original_accuracy = sum(
            doc.get("document_type") == expected_type
            for doc in original_top5
        ) / len(original_top5)

        adjusted_accuracy = sum(
            doc.get("document_type") == expected_type
            for doc in adjusted_top5
        ) / len(adjusted_top5)

        original_ranks = [
            rank
            for rank, doc in enumerate(original_top5, start=1)
            if doc.get("document_type") == expected_type
        ]

        adjusted_ranks = [
            rank
            for rank, doc in enumerate(adjusted_top5, start=1)
            if doc.get("document_type") == expected_type
        ]

        original_first_match = (
            original_ranks[0] if original_ranks else None
        )

        adjusted_first_match = (
            adjusted_ranks[0] if adjusted_ranks else None
        )

    else:
        original_accuracy = None
        adjusted_accuracy = None
        original_first_match = None
        adjusted_first_match = None

    return {
        "query_id": query_id,
        "question": question,
        "expected_type": expected_type,
        "detected_type": detected_type,
        "original_top5_type_accuracy": original_accuracy,
        "adjusted_top5_type_accuracy": adjusted_accuracy,
        "original_first_match_rank": original_first_match,
        "adjusted_first_match_rank": adjusted_first_match,
        "original_top5": original_top5,
        "adjusted_top5": adjusted_top5,
    }


def main():

    with QUERY_FILE.open("r", encoding="utf-8") as file:
        queries = json.load(file)

    results = []

    print("=" * 75)
    print("AEROSPACE COMPLIANCE RAG - RETRIEVAL EVALUATION")
    print("=" * 75)

    for item in queries:
        result = evaluate_query(item)
        results.append(result)

    # 6. Aggregate metrics
    typed_results = [
        result
        for result in results
        if result["expected_type"] is not None
    ]

    if typed_results:
        original_avg = sum(
            result["original_top5_type_accuracy"]
            for result in typed_results
        ) / len(typed_results)

        adjusted_avg = sum(
            result["adjusted_top5_type_accuracy"]
            for result in typed_results
        ) / len(typed_results)
    else:
        original_avg = adjusted_avg = 0.0

    print("\n" + "=" * 75)
    print("AGGREGATE RESULTS")
    print("=" * 75)

    print(f"Total queries: {len(results)}")
    print(f"Queries with expected document type: {len(typed_results)}")

    print(
        f"Original average type accuracy@5: "
        f"{original_avg:.2%}"
    )

    print(
        f"Adjusted average type accuracy@5: "
        f"{adjusted_avg:.2%}"
    )

    # 7. Export query-level results
    csv_path = OUTPUT_DIR / "retrieval_evaluation.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query_id",
                "question",
                "expected_type",
                "detected_type",
                "original_top5_type_accuracy",
                "adjusted_top5_type_accuracy",
                "original_first_match_rank",
                "adjusted_first_match_rank",
            ],
        )

        writer.writeheader()

        for result in results:
            writer.writerow({
                key: result.get(key)
                for key in writer.fieldnames
            })

    # 8. Export detailed JSON
    json_path = OUTPUT_DIR / "retrieval_evaluation_details.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nEvaluation files created:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
