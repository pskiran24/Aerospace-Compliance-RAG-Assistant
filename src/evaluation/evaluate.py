import argparse, json
from pathlib import Path
from src.retrieval.hybrid import hybrid_search

def evaluate(path):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    source_hits = term_hits = 0
    for row in rows:
        docs = hybrid_search(row["question"], 10)
        source = row.get("source_contains", "").lower()
        if source and any(source in d.get("source", "").lower() for d in docs):
            source_hits += 1
        terms = [t.lower() for t in row.get("expected_terms", [])]
        text = " ".join(d.get("text", "") for d in docs).lower()
        if terms and all(t in text for t in terms):
            term_hits += 1
    n = len(rows)
    return {"questions": n, "source_hit_rate": source_hits / n if n else 0,
            "expected_term_coverage": term_hits / n if n else 0,
            "note": "Heuristic starter metric; not an expert-validated RAG benchmark."}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/evaluation/questions.jsonl")
    args = p.parse_args()
    print(json.dumps(evaluate(Path(args.input)), indent=2))

if __name__ == "__main__":
    main()
