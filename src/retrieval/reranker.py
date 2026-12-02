
import re
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.config import settings


# Initial experimental metadata preference.
# Tune this using a retrieval evaluation dataset.
DOCUMENT_TYPE_BOOST = 0.5


@lru_cache
def model():
    """Load and cache the CrossEncoder model."""
    return CrossEncoder(settings().reranker_model)


def detect_document_type(query):
    """
    Detect an explicitly mentioned FAA document type.

    Returns:
        AD, AC, SAIB, or None
    """

    query = query.lower()

    if re.search(
        r"\bsaib\b|special airworthiness information bulletin",
        query,
    ):
        return "SAIB"

    if re.search(
        r"\bairworthiness directive\b|\bads\b",
        query,
    ):
        return "AD"

    if re.search(
        r"\badvisory circular\b|\bacs\b",
        query,
    ):
        return "AC"

    return None


def apply_document_type_boost(
    docs,
    requested_type,
    boost=DOCUMENT_TYPE_BOOST,
):
    """
    Apply a small metadata preference after relevance scoring.

    Original CrossEncoder scores are preserved as rerank_score.
    Adjusted scores are stored as final_score.
    """

    if not docs:
        return []

    if requested_type is None:
        return [
            {
                **doc,
                "final_score": doc["rerank_score"],
                "metadata_boost": 0.0,
            }
            for doc in docs
        ]

    has_matching_type = any(
        doc.get("document_type") == requested_type
        for doc in docs
    )

    # Do not alter ranking if no matching type was retrieved.
    if not has_matching_type:
        return [
            {
                **doc,
                "final_score": doc["rerank_score"],
                "metadata_boost": 0.0,
            }
            for doc in docs
        ]

    adjusted = []

    for doc in docs:
        matching = doc.get("document_type") == requested_type

        metadata_boost = boost if matching else 0.0

        adjusted.append({
            **doc,
            "metadata_boost": metadata_boost,
            "final_score": doc["rerank_score"] + metadata_boost,
        })

    return sorted(
        adjusted,
        key=lambda doc: doc["final_score"],
        reverse=True,
    )


def rerank(query, docs, limit=5):
    """
    Rerank documents using CrossEncoder relevance scores,
    then apply an optional document-type preference.
    """

    if not docs:
        return []

    scores = model().predict(
        [
            (query, doc["text"])
            for doc in docs
        ]
    )

    ranked = [
        {
            **doc,
            "rerank_score": float(score),
        }
        for doc, score in zip(docs, scores)
    ]

    # First establish semantic relevance ranking.
    ranked.sort(
        key=lambda doc: doc["rerank_score"],
        reverse=True,
    )

    # Apply metadata preference only after relevance scoring.
    requested_type = detect_document_type(query)

    ranked = apply_document_type_boost(
        ranked,
        requested_type,
    )

    return ranked[:limit]
