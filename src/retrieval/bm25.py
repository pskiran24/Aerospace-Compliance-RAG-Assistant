import pickle
import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from src.config import settings

def tokens(text):
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", text.lower())

class BM25Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.index = BM25Okapi([tokens(c["text"]) for c in chunks]) if chunks else None
    def search(self, query, limit=12):
        if self.index is None:
            return []
        scores = self.index.get_scores(tokens(query))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:limit]
        return [{**self.chunks[i], "bm25_score": float(score)}
                for i, score in ranked if score > 0]
    def save(self):
        path = settings().index_dir / "bm25.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.chunks, f)
    @classmethod
    def load(cls):
        path = settings().index_dir / "bm25.pkl"
        if not path.exists():
            return cls([])
        with path.open("rb") as f:
            return cls(pickle.load(f))
