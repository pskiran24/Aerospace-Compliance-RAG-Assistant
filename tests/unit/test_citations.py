import pytest

from src.rag.citations import resolve_citations


@pytest.fixture
def evidence():
    return [
        {
            "source": "2024-06.pdf",
            "document_type": "SAIB",
            "page": 1,
            "chunk_id": "chunk-001",
            "text": "This is information only. Recommendations aren't mandatory.",
        },
        {
            "source": "AC_120-16G.pdf",
            "document_type": "AC",
            "page": 12,
            "chunk_id": "chunk-002",
            "text": "Maintenance guidance.",
        },
    ]


def test_valid_bracket_citation(evidence):
    result = resolve_citations(
        "SAIB recommendations are not mandatory [E1].",
        evidence,
    )

    assert "[2024-06.pdf, PDF p. 1]" in result["answer"]
    assert result["citation_validation"]["all_citations_valid"] is True
    assert result["citation_validation"]["valid_evidence_ids"] == ["E1"]


def test_valid_parenthesis_citation(evidence):
    result = resolve_citations(
        "Maintenance guidance is provided (E2).",
        evidence,
    )

    assert "[AC_120-16G.pdf, PDF p. 12]" in result["answer"]
    assert result["citation_validation"]["all_citations_valid"] is True


def test_invalid_evidence_id(evidence):
    result = resolve_citations(
        "This claim uses an unknown source [E99].",
        evidence,
    )

    validation = result["citation_validation"]

    assert "E99" in validation["invalid_evidence_ids"]
    assert validation["all_citations_valid"] is False


def test_unrecognized_numeric_reference(evidence):
    result = resolve_citations(
        "This claim has an unsupported reference [3].",
        evidence,
    )

    validation = result["citation_validation"]

    assert validation["unresolved_references"]
    assert validation["all_citations_valid"] is False


def test_answer_without_citations(evidence):
    result = resolve_citations(
        "SAIB recommendations are not mandatory.",
        evidence,
    )

    validation = result["citation_validation"]

    assert validation["citation_count"] == 0
    assert validation["all_citations_valid"] is False


def test_duplicate_citations(evidence):
    result = resolve_citations(
        "First claim [E1]. Second claim [E1].",
        evidence,
    )

    validation = result["citation_validation"]

    assert validation["citation_count"] == 2
    assert validation["valid_evidence_ids"] == ["E1"]
    assert validation["all_citations_valid"] is True
