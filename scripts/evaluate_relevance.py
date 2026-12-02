
import csv
import json
import math
from pathlib import Path


# ---------------------------------------------------------
# 1. PATH CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DETAILS_PATH = (
    ROOT
    / "data"
    / "evaluation"
    / "results"
    / "retrieval_evaluation_details.json"
)

JUDGMENTS_PATH = (
    ROOT
    / "data"
    / "evaluation"
    / "relevance_judgments.json"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "evaluation"
    / "results"
)

TOP_K = 5


# ---------------------------------------------------------
# 2. HUMAN RELEVANCE JUDGMENTS
# ---------------------------------------------------------

# Relevance scale:
# 2 = Directly answers the question
# 1 = Useful supporting context
# 0 = Irrelevant
#
# Grades are in adjusted_top5 ranking order.

CONFIRMED_GRADES = {
    "Q001": [2, 2, 2, 0, 0],
    "Q002": [2, 1, 1, 0, 0],
    "Q003": [2, 2, 2, 0, 0],
    "Q004": [2, 1, 2, 1, 2],
    "Q005": [2, 2, 2, 1, 2],
    "Q006": [2, 2, 2, 0, 0],
    "Q007": [2, 2, 1, 2, 2],
    "Q008": [0, 1, 2, 2, 0],
}


# Additional judgments for chunks appearing in the
# original ranking but not in the adjusted ranking.
#
# Q005's AC chunk discusses airworthiness release
# procedures, not AD applicability, so its grade is 0.

ADDITIONAL_JUDGMENTS = {
    "Q005": {
        "a91a9aaea2e46ecf4b9245adc022fed361fe3526": 0
    }
}


# ---------------------------------------------------------
# 3. LOAD EVALUATION DATA
# ---------------------------------------------------------

def load_details():
    """Load original and adjusted retrieval results."""

    if not DETAILS_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation details not found: {DETAILS_PATH}"
        )

    with DETAILS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------
# 4. CREATE CHUNK-LEVEL RELEVANCE JUDGMENTS
# ---------------------------------------------------------

def create_judgments(details):
    """
    Associate human relevance grades with chunk IDs.

    The same chunk receives the same grade regardless
    of whether it appears in the original or adjusted ranking.
    """

    judgments = {}

    for query in details:

        query_id = query["query_id"]

        if query_id not in CONFIRMED_GRADES:
            raise ValueError(
                f"Missing confirmed relevance grades for {query_id}"
            )

        original_docs = query["original_top5"]
        adjusted_docs = query["adjusted_top5"]

        grades = CONFIRMED_GRADES[query_id]

        if len(original_docs) != TOP_K:
            raise ValueError(
                f"{query_id}: original ranking must contain {TOP_K} documents"
            )

        if len(adjusted_docs) != TOP_K:
            raise ValueError(
                f"{query_id}: adjusted ranking must contain {TOP_K} documents"
            )

        if len(grades) != TOP_K:
            raise ValueError(
                f"{query_id}: expected {TOP_K} relevance grades"
            )

        # First, assign grades to adjusted ranking chunks.
        query_judgments = {
            doc["chunk_id"]: grade
            for doc, grade in zip(adjusted_docs, grades)
        }

        # Add explicitly confirmed judgments for additional chunks.
        additional = ADDITIONAL_JUDGMENTS.get(
            query_id,
            {}
        )

        query_judgments.update(additional)

        # Check that every chunk in both rankings is judged.
        all_chunk_ids = {
            doc["chunk_id"]
            for doc in original_docs + adjusted_docs
        }

        missing_chunks = all_chunk_ids - set(query_judgments)

        if missing_chunks:
            raise ValueError(
                f"{query_id}: missing relevance judgments for "
                f"chunks: {missing_chunks}"
            )

        judgments[query_id] = query_judgments

    # Save reusable human judgments.
    JUDGMENTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with JUDGMENTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            judgments,
            file,
            indent=4
        )

    print(f"Saved relevance judgments: {JUDGMENTS_PATH}")

    return judgments


# ---------------------------------------------------------
# 5. PRECISION@K
# ---------------------------------------------------------

def precision_at_k(ranking, grades, k=TOP_K):
    """
    Fraction of retrieved chunks that are relevant.

    Grades 1 and 2 are considered relevant.
    """

    relevant_count = sum(
        grades[doc["chunk_id"]] > 0
        for doc in ranking[:k]
    )

    return relevant_count / k


# ---------------------------------------------------------
# 6. POOLED RECALL@K
# ---------------------------------------------------------

def recall_at_k(ranking, grades, k=TOP_K):
    """
    Fraction of judged relevant chunks retrieved in top K.

    This is pooled recall, not full-corpus recall.
    """

    total_relevant = sum(
        grade > 0
        for grade in grades.values()
    )

    if total_relevant == 0:
        return 0.0

    retrieved_relevant = sum(
        grades[doc["chunk_id"]] > 0
        for doc in ranking[:k]
    )

    return retrieved_relevant / total_relevant


# ---------------------------------------------------------
# 7. MEAN RECIPROCAL RANK
# ---------------------------------------------------------

def reciprocal_rank(ranking, grades):
    """
    Reciprocal rank of the first relevant result.

    Example:
    First relevant result at rank 1 -> 1.0
    First relevant result at rank 2 -> 0.5
    First relevant result at rank 3 -> 0.333
    """

    for rank, doc in enumerate(ranking, start=1):

        if grades[doc["chunk_id"]] > 0:
            return 1.0 / rank

    return 0.0


# ---------------------------------------------------------
# 8. DISCOUNTED CUMULATIVE GAIN
# ---------------------------------------------------------

def dcg_at_k(ranking, grades, k=TOP_K):
    """
    Calculate DCG using graded relevance.

    Gain:
    Grade 2 -> 3
    Grade 1 -> 1
    Grade 0 -> 0

    Higher-ranked relevant chunks receive more weight.
    """

    dcg = 0.0

    for rank, doc in enumerate(ranking[:k], start=1):

        relevance = grades[doc["chunk_id"]]

        gain = (2 ** relevance) - 1

        discount = math.log2(rank + 1)

        dcg += gain / discount

    return dcg


# ---------------------------------------------------------
# 9. NORMALIZED DCG@K
# ---------------------------------------------------------

def ndcg_at_k(ranking, grades, k=TOP_K):
    """
    Compare actual DCG with ideal DCG.

    Ideal ranking places the most relevant chunks first.
    """

    actual_dcg = dcg_at_k(
        ranking,
        grades,
        k
    )

    ideal_grades = sorted(
        grades.values(),
        reverse=True
    )

    ideal_dcg = 0.0

    for rank, relevance in enumerate(
        ideal_grades[:k],
        start=1
    ):

        gain = (2 ** relevance) - 1

        discount = math.log2(rank + 1)

        ideal_dcg += gain / discount

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


# ---------------------------------------------------------
# 10. CALCULATE ALL METRICS
# ---------------------------------------------------------

def calculate_metrics(ranking, grades):

    return {
        "precision_at_5": precision_at_k(
            ranking,
            grades
        ),

        "pooled_recall_at_5": recall_at_k(
            ranking,
            grades
        ),

        "mrr": reciprocal_rank(
            ranking,
            grades
        ),

        "ndcg_at_5": ndcg_at_k(
            ranking,
            grades
        ),
    }


# ---------------------------------------------------------
# 11. EVALUATE ORIGINAL VS ADJUSTED RANKINGS
# ---------------------------------------------------------

def evaluate_rankings(details, judgments):

    results = []

    for query in details:

        query_id = query["query_id"]

        grades = judgments[query_id]

        original_metrics = calculate_metrics(
            query["original_top5"],
            grades
        )

        adjusted_metrics = calculate_metrics(
            query["adjusted_top5"],
            grades
        )

        row = {
            "query_id": query_id,
            "question": query["question"],
        }

        for metric, value in original_metrics.items():

            row[f"original_{metric}"] = round(
                value,
                4
            )

        for metric, value in adjusted_metrics.items():

            row[f"adjusted_{metric}"] = round(
                value,
                4
            )

        results.append(row)

    return results


# ---------------------------------------------------------
# 12. CALCULATE MACRO AVERAGE AND IMPROVEMENT
# ---------------------------------------------------------

def calculate_summary(results):

    metric_names = [
        "precision_at_5",
        "pooled_recall_at_5",
        "mrr",
        "ndcg_at_5",
    ]

    summary = {}

    for metric in metric_names:

        original_values = [
            row[f"original_{metric}"]
            for row in results
        ]

        adjusted_values = [
            row[f"adjusted_{metric}"]
            for row in results
        ]

        original_average = (
            sum(original_values) / len(original_values)
        )

        adjusted_average = (
            sum(adjusted_values) / len(adjusted_values)
        )

        summary[metric] = {
            "original_average": round(
                original_average,
                4
            ),

            "adjusted_average": round(
                adjusted_average,
                4
            ),

            "change": round(
                adjusted_average - original_average,
                4
            ),
        }

    return summary


# ---------------------------------------------------------
# 13. EXPORT RESULTS
# ---------------------------------------------------------

def export_results(results, summary):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export per-query CSV.
    csv_path = OUTPUT_DIR / "relevance_evaluation.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()

        writer.writerows(results)

    # Export summary JSON.
    summary_path = (
        OUTPUT_DIR
        / "relevance_evaluation_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return csv_path, summary_path


# ---------------------------------------------------------
# 14. PRINT EVALUATION REPORT
# ---------------------------------------------------------

def print_report(results, summary, judgments):

    print("\n")
    print("=" * 75)
    print("       AEROSPACE COMPLIANCE RAG - RELEVANCE EVALUATION")
    print("=" * 75)

    print(f"\nTotal queries evaluated: {len(results)}")

    total_judgments = sum(
        len(query_judgments)
        for query_judgments in judgments.values()
    )

    print(f"Total judged chunks: {total_judgments}")

    print("\nAVERAGE METRICS")
    print("-" * 75)

    print(
        f"{'Metric':25}"
        f"{'Original':15}"
        f"{'Adjusted':15}"
        f"{'Change':15}"
    )

    print("-" * 75)

    for metric, values in summary.items():

        print(
            f"{metric:25}"
            f"{values['original_average']:<15.4f}"
            f"{values['adjusted_average']:<15.4f}"
            f"{values['change']:+.4f}"
        )

    print("\nPER-QUERY RESULTS")
    print("-" * 75)

    for row in results:

        print(f"\n{row['query_id']}: {row['question']}")

        for metric in [
            "precision_at_5",
            "pooled_recall_at_5",
            "mrr",
            "ndcg_at_5",
        ]:

            original = row[f"original_{metric}"]

            adjusted = row[f"adjusted_{metric}"]

            print(
                f"  {metric:22}: "
                f"{original:.4f} -> {adjusted:.4f}"
            )


# ---------------------------------------------------------
# 15. MAIN
# ---------------------------------------------------------

def main():

    print("Loading retrieval evaluation results...")

    details = load_details()

    if len(details) != len(CONFIRMED_GRADES):

        raise ValueError(
            "The number of evaluation queries does not "
            "match the confirmed relevance judgments."
        )

    print("Creating chunk-level relevance judgments...")

    judgments = create_judgments(details)

    print("Calculating retrieval metrics...")

    results = evaluate_rankings(
        details,
        judgments
    )

    summary = calculate_summary(results)

    csv_path, summary_path = export_results(
        results,
        summary
    )

    print_report(
        results,
        summary,
        judgments
    )

    print("\n")
    print("=" * 75)
    print("EVALUATION COMPLETED")
    print("=" * 75)

    print(f"\nRelevance judgments: {JUDGMENTS_PATH}")
    print(f"Evaluation CSV:      {csv_path}")
    print(f"Summary JSON:        {summary_path}")


if __name__ == "__main__":
    main()
