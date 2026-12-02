import csv
import json
import re
import time
from pathlib import Path
from difflib import SequenceMatcher

from src.rag.chain import answer_question


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = ROOT / "data" / "evaluation" / "reference_answers.json"
RESULTS_DIR = ROOT / "data" / "evaluation" / "results"

JSON_OUTPUT = RESULTS_DIR / "answer_evaluation.json"
CSV_OUTPUT = RESULTS_DIR / "answer_evaluation.csv"
SUMMARY_OUTPUT = RESULTS_DIR / "answer_evaluation_summary.json"


STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for",
    "is", "are", "was", "were", "be", "by", "with", "that",
    "this", "their", "its", "as", "on", "at", "from", "may",
    "can", "must", "should", "does", "do", "what", "which",
    "how", "about", "within", "under", "each"
}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return [word for word in words if word not in STOPWORDS]


def key_point_coverage(answer, key_points):
    answer_tokens = set(tokenize(answer))
    results = []

    for point in key_points:
        point_tokens = set(tokenize(point))

        if not point_tokens:
            matched = False
            overlap = 0.0
        else:
            overlap = len(answer_tokens & point_tokens) / len(point_tokens)
            matched = overlap >= 0.50

        results.append({
            "key_point": point,
            "matched": matched,
            "token_overlap": round(overlap, 4),
        })

    total = len(results)
    matched_count = sum(item["matched"] for item in results)

    return {
        "matched": matched_count,
        "total": total,
        "coverage": round(matched_count / total, 4) if total else 0.0,
        "details": results,
    }


def reference_similarity(answer, reference):
    answer_tokens = tokenize(answer)
    reference_tokens = tokenize(reference)

    if not answer_tokens or not reference_tokens:
        return 0.0

    answer_text = " ".join(answer_tokens)
    reference_text = " ".join(reference_tokens)

    return round(
        SequenceMatcher(None, answer_text, reference_text).ratio(),
        4,
    )


def expected_source_coverage(expected_sources, retrieved_sources):
    retrieved = set()

    for source in retrieved_sources:
        filename = Path(str(source.get("source") or "")).name
        page = source.get("page")

        if filename and page is not None:
            retrieved.add((filename, int(page)))

    expected = set()

    for item in expected_sources:
        filename = item["file"]

        for page in item["pages"]:
            expected.add((filename, int(page)))

    matched = expected & retrieved

    return {
        "matched_pages": len(matched),
        "expected_pages": len(expected),
        "coverage": round(len(matched) / len(expected), 4)
        if expected else 0.0,
        "matched": [
            {"file": filename, "page": page}
            for filename, page in sorted(matched)
        ],
        "missing": [
            {"file": filename, "page": page}
            for filename, page in sorted(expected - matched)
        ],
    }


def evaluate_question(item):
    question_id = item["id"]
    question = item["question"]

    print(f"\n[{question_id}] {question}")

    start = time.perf_counter()

    try:
        result = answer_question(question)

        latency = round(time.perf_counter() - start, 3)

        answer = result.get("answer", "")
        sources = result.get("sources", [])
        citation_validation = result.get("citation_validation", {})

        key_points = key_point_coverage(
            answer,
            item.get("key_points", []),
        )

        similarity = reference_similarity(
            answer,
            item["reference_answer"],
        )

        source_coverage = expected_source_coverage(
            item.get("expected_sources", []),
            sources,
        )

        citation_count = citation_validation.get("citation_count", 0)

        record = {
            "id": question_id,
            "question": question,
            "reference_answer": item["reference_answer"],
            "generated_answer": answer,
            "abstained": result.get("abstained", False),
            "blocked": result.get("blocked", False),
            "block_reason": result.get("block_reason"),
            "latency_seconds": latency,
            "key_point_coverage": key_points,
            "reference_similarity": similarity,
            "expected_source_coverage": source_coverage,
            "citation_validation": citation_validation,
            "has_citations": citation_count > 0,
            "retrieved_sources": sources,
            "limitations": item.get("limitations", []),
        }

        print(
            f"  Key-point coverage: "
            f"{key_points['matched']}/{key_points['total']}"
        )
        print(f"  Reference similarity: {similarity:.4f}")
        print(
            f"  Expected-source coverage: "
            f"{source_coverage['matched_pages']}/"
            f"{source_coverage['expected_pages']}"
        )
        print(f"  Citations: {citation_count}")
        print(f"  Latency: {latency}s")

        return record

    except Exception as exc:
        latency = round(time.perf_counter() - start, 3)

        print(f"  ERROR: {type(exc).__name__}: {exc}")

        return {
            "id": question_id,
            "question": question,
            "error": f"{type(exc).__name__}: {exc}",
            "latency_seconds": latency,
        }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with REFERENCE_PATH.open("r", encoding="utf-8-sig") as file:
        benchmark = json.load(file)

    questions = benchmark["questions"]

    print("=" * 65)
    print("AEROSPACE COMPLIANCE RAG - ANSWER EVALUATION")
    print("=" * 65)
    print(f"Benchmark version: {benchmark.get('benchmark_version')}")
    print(f"Questions: {len(questions)}")
    print("\nStarting evaluation. Each question calls the local RAG pipeline.")

    records = []

    for item in questions:
        records.append(evaluate_question(item))

    successful = [r for r in records if "error" not in r]

    if not successful:
        print("\nNo questions completed successfully.")
        return

    total = len(successful)

    average_latency = sum(
        r["latency_seconds"] for r in successful
    ) / total

    average_key_coverage = sum(
        r["key_point_coverage"]["coverage"] for r in successful
    ) / total

    average_similarity = sum(
        r["reference_similarity"] for r in successful
    ) / total

    average_source_coverage = sum(
        r["expected_source_coverage"]["coverage"] for r in successful
    ) / total

    citation_valid_count = sum(
        r["citation_validation"].get("all_citations_valid", False)
        and r["has_citations"]
        for r in successful
    )

    summary = {
        "benchmark_version": benchmark.get("benchmark_version"),
        "total_questions": len(questions),
        "successful_questions": total,
        "failed_questions": len(records) - total,
        "average_latency_seconds": round(average_latency, 3),
        "average_key_point_coverage": round(average_key_coverage, 4),
        "average_reference_similarity": round(average_similarity, 4),
        "average_expected_source_coverage": round(
            average_source_coverage, 4
        ),
        "questions_with_valid_citations": citation_valid_count,
        "citation_validity_rate": round(
            citation_valid_count / total, 4
        ),
        "abstained_questions": sum(
            r.get("abstained", False) for r in successful
        ),
        "blocked_questions": sum(
            r.get("blocked", False) for r in successful
        ),
        "evaluation_note": (
            "Heuristic metrics only. Text similarity and key-point "
            "matching do not establish factual correctness or semantic "
            "citation support. Manual review is required."
        ),
    }

    with JSON_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(
            {"summary": summary, "results": records},
            file,
            indent=2,
            ensure_ascii=False,
        )

    csv_fields = [
        "id",
        "question",
        "generated_answer",
        "abstained",
        "blocked",
        "latency_seconds",
        "key_points_matched",
        "key_points_total",
        "key_point_coverage",
        "reference_similarity",
        "expected_pages_matched",
        "expected_pages_total",
        "expected_source_coverage",
        "citation_count",
        "all_citations_valid",
        "error",
    ]

    with CSV_OUTPUT.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()

        for r in records:
            kp = r.get("key_point_coverage", {})
            sc = r.get("expected_source_coverage", {})
            cv = r.get("citation_validation", {})

            writer.writerow({
                "id": r["id"],
                "question": r["question"],
                "generated_answer": r.get("generated_answer", ""),
                "abstained": r.get("abstained", ""),
                "blocked": r.get("blocked", ""),
                "latency_seconds": r["latency_seconds"],
                "key_points_matched": kp.get("matched", ""),
                "key_points_total": kp.get("total", ""),
                "key_point_coverage": kp.get("coverage", ""),
                "reference_similarity": r.get(
                    "reference_similarity", ""
                ),
                "expected_pages_matched": sc.get(
                    "matched_pages", ""
                ),
                "expected_pages_total": sc.get(
                    "expected_pages", ""
                ),
                "expected_source_coverage": sc.get(
                    "coverage", ""
                ),
                "citation_count": cv.get("citation_count", ""),
                "all_citations_valid": cv.get(
                    "all_citations_valid", ""
                ),
                "error": r.get("error", ""),
            })

    with SUMMARY_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nGenerated files:")
    print(JSON_OUTPUT)
    print(CSV_OUTPUT)
    print(SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
