
from src.retrieval.reranker import (
    apply_document_type_boost,
    detect_document_type,
)


def sample_docs():
    return [
        {
            "chunk_id": "1",
            "document_type": "AC",
            "rerank_score": 5.5,
        },
        {
            "chunk_id": "2",
            "document_type": "AD",
            "rerank_score": 5.2,
        },
        {
            "chunk_id": "3",
            "document_type": "AD",
            "rerank_score": 4.0,
        },
    ]


def test_detect_saib():
    assert detect_document_type(
        "Are SAIB recommendations mandatory?"
    ) == "SAIB"


def test_detect_ad():
    assert detect_document_type(
        "What does an Airworthiness Directive require?"
    ) == "AD"


def test_detect_ac():
    assert detect_document_type(
        "Explain Advisory Circular AC 120-16G"
    ) == "AC"


def test_general_query_has_no_type():
    assert detect_document_type(
        "What are aircraft maintenance requirements?"
    ) is None


def test_matching_type_receives_boost():
    results = apply_document_type_boost(
        sample_docs(),
        "AD",
        boost=0.5,
    )

    assert results[0]["document_type"] == "AD"
    assert results[0]["final_score"] == 5.7


def test_original_score_is_preserved():
    results = apply_document_type_boost(
        sample_docs(),
        "AD",
        boost=0.5,
    )

    ad_doc = next(
        doc for doc in results
        if doc["chunk_id"] == "2"
    )

    assert ad_doc["rerank_score"] == 5.2
    assert ad_doc["metadata_boost"] == 0.5
    assert ad_doc["final_score"] == 5.7


def test_no_matching_type_does_not_change_ranking():
    docs = sample_docs()

    results = apply_document_type_boost(
        docs,
        "SAIB",
        boost=0.5,
    )

    assert [d["chunk_id"] for d in results] == [
        "1", "2", "3"
    ]

    assert all(
        d["metadata_boost"] == 0.0
        for d in results
    )


def test_general_query_preserves_ranking():
    docs = sample_docs()

    results = apply_document_type_boost(
        docs,
        None,
    )

    assert [d["chunk_id"] for d in results] == [
        "1", "2", "3"
    ]
