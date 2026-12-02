import pytest
from src.ingestion.chunker import chunk_pages

def test_chunking_preserves_source_and_page():
    pages = [{"text": "text " * 100, "source": "doc.pdf", "doc_id": "AD-1", "page": 4}]
    chunks = chunk_pages(pages, 50, 10)
    assert len(chunks) > 1
    assert all(c["source"] == "doc.pdf" and c["page"] == 4 for c in chunks)

def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([], 10, 10)
