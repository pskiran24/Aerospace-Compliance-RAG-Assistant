import pickle
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from src.config import settings


def tokens(text):
    return re.findall(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]*",
        text.lower()
    )


class BM25Index:
    def __init__(self, chunks):
        self.chunks = chunks

        self.index = (
            BM25Okapi([tokens(c["text"]) for c in chunks])
            if chunks else None
        )

    def search(self, query, limit=12):
        if self.index is None:
            return []

        scores = self.index.get_scores(tokens(query))

        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )[:limit]

        return [
            {
                **self.chunks[i],
                "bm25_score": float(score)
            }
            for i, score in ranked
            if score > 0
        ]

    def save(self):
        path = settings().index_dir / "bm25.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("wb") as f:
            pickle.dump(self.chunks, f)

        load_bm25_index.cache_clear()

    @classmethod
    def load(cls):
        return load_bm25_index()


@lru_cache(maxsize=1)
def load_bm25_index():
    """
    Load the local BM25 index when available.
    Otherwise rebuild it from Qdrant Cloud payloads.
    """

    path = settings().index_dir / "bm25.pkl"

    if path.exists():
        print("Loading BM25 index from local storage...")

        with path.open("rb") as f:
            return BM25Index(pickle.load(f))

    print("Local BM25 index not found.")
    print("Building BM25 index from Qdrant Cloud...")

    from src.retrieval.dense import client

    cfg = settings()
    db = client()

    chunks = []
    offset = None

    while True:
        records, next_offset = db.scroll(
            collection_name=cfg.collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for record in records:
            payload = record.payload or {}

            if payload.get("text"):
                chunks.append(payload)

        if next_offset is None:
            break

        offset = next_offset

    print(f"Loaded {len(chunks)} chunks from Qdrant.")

    if not chunks:
        raise RuntimeError(
            "No chunks found in Qdrant. "
            "Cannot build the BM25 index."
        )

    return BM25Index(chunks)
