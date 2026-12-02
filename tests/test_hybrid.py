from src.retrieval.hybrid import rrf

def test_rrf_deduplicates_and_ranks():
    a, b = {"chunk_id": "a"}, {"chunk_id": "b"}
    result = rrf([[a, b], [a]])
    assert len(result) == 2
    assert result[0]["chunk_id"] == "a"
