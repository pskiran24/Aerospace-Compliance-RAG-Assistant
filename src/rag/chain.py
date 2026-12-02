
from src.config import settings
from src.retrieval.hybrid import hybrid_search
from src.retrieval.reranker import rerank
from src.generation.provider import generate, ABSTENTION
from src.rag.citations import resolve_citations
from src.rag.guardrails import check_query


def empty_citation_validation():
    return {
        "citation_count": 0,
        "valid_evidence_ids": [],
        "invalid_evidence_ids": [],
        "unresolved_references": [],
        "all_citations_valid": False,
    }


def format_sources(evidence):
    """Return retrieved evidence with document metadata."""

    return [
        {
            "source": doc.get("source"),
            "doc_id": doc.get("doc_id"),
            "title": doc.get("title"),
            "document_type": doc.get("document_type", "UNKNOWN"),
            "page": doc.get("page"),
            "chunk_id": doc.get("chunk_id"),
            "text": doc.get("text"),
        }
        for doc in evidence
    ]


def normalize_generated_answer(raw_answer):
    """
    Handle contradictory output containing both an answer
    and the complete abstention message.

    If substantive content precedes the abstention message,
    retain the preceding answer.

    If the response contains only an abstention, return
    the exact abstention message.
    """

    if not isinstance(raw_answer, str) or not raw_answer.strip():
        return ABSTENTION, True

    answer = raw_answer.strip()

    abstention_position = answer.lower().find(
        ABSTENTION.lower()
    )

    if abstention_position == -1:
        return answer, False

    preceding_answer = answer[:abstention_position].strip()

    if preceding_answer:
        return preceding_answer, False

    return ABSTENTION, True


def answer_question(question, top_k=None):

    # 1. Validate user input
    guardrail_result = check_query(question)

    if not guardrail_result["allowed"]:
        return {
            "answer": guardrail_result["message"],
            "abstained": True,
            "blocked": True,
            "block_reason": guardrail_result["reason"],
            "sources": [],
            "citation_validation": empty_citation_validation(),
        }

    # 2. Load configuration
    cfg = settings()

    # 3. Hybrid retrieval
    candidates = hybrid_search(
        question,
        cfg.candidates,
    )

    # 4. Reranking
    k = top_k or cfg.top_k

    if cfg.enable_reranker:
        evidence = rerank(
            question,
            candidates,
            k,
        )
    else:
        evidence = candidates[:k]

    # 5. Handle empty retrieval
    if not evidence:
        return {
            "answer": ABSTENTION,
            "abstained": True,
            "blocked": False,
            "block_reason": None,
            "sources": [],
            "citation_validation": empty_citation_validation(),
        }

    # 6. Generate answer
    raw_answer = generate(
        question,
        evidence,
    )

    # 7. Normalize contradictory answer/abstention output
    final_answer, abstained = normalize_generated_answer(
        raw_answer
    )

    if abstained:
        return {
            "answer": ABSTENTION,
            "abstained": True,
            "blocked": False,
            "block_reason": None,
            "sources": format_sources(evidence),
            "citation_validation": empty_citation_validation(),
        }

    # 8. Resolve evidence IDs into PDF citations
    citation_result = resolve_citations(
        final_answer,
        evidence,
    )

    # 9. Return final response
    return {
        "answer": citation_result["answer"],
        "abstained": False,
        "blocked": False,
        "block_reason": None,
        "sources": format_sources(evidence),
        "citation_validation": citation_result["citation_validation"],
    }
