
from collections import defaultdict

from src.config import settings
from src.retrieval.bm25 import BM25Index
from src.retrieval.dense import search_dense


def rrf(lists, k=60):
    """Combine ranked lists using Reciprocal Rank Fusion."""

    scores = defaultdict(float)
    docs = {}

    for result_list in lists:
        for rank, doc in enumerate(result_list, 1):
            key = doc["chunk_id"]

            scores[key] += 1.0 / (k + rank)
            docs[key] = doc

    return [
        {
            **docs[key],
            "rrf_score": scores[key],
        }
        for key in sorted(
            scores,
            key=scores.get,
            reverse=True,
        )
    ]


def hybrid_search(query, limit=5):
    """
    Retrieve candidates using BM25 and dense search,
    then combine them using RRF.

    Document-type preferences are handled by the reranker.
    """

    cfg = settings()

    lexical = BM25Index.load().search(
        query,
        cfg.candidates,
    )

    semantic = search_dense(
        query,
        cfg.candidates,
    )

    fused_results = rrf(
        [lexical, semantic]
    )

    return fused_results[:limit]
