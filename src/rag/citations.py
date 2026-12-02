
import re


# ---------------------------------------------------------
# Citation patterns
# ---------------------------------------------------------

# Supports:
# [E1]
# (E1)
# [SAIB: E1]
# [AD: E2]
EVIDENCE_ID_PATTERN = re.compile(
    r"\[(?:[A-Z][A-Z0-9_-]*\s*:\s*)?E(?P<bracket>\d+)\]"
    r"|\(E(?P<paren>\d+)\)",
    re.IGNORECASE,
)

# Matches resolved PDF citations:
# [2023-09.pdf, PDF p. 1]
PDF_CITATION_PATTERN = re.compile(
    r"\[(?P<source>[^\[\]\r\n]+?),\s*PDF\s+p\.\s*"
    r"(?P<page>\d+|Unknown page)\]",
    re.IGNORECASE,
)

# Detect unresolved bracketed references.
UNRESOLVED_REFERENCE_PATTERN = re.compile(
    r"\[([^\[\]\r\n]+)\]"
)


# ---------------------------------------------------------
# Citation normalization
# ---------------------------------------------------------

def normalize_grouped_evidence_ids(answer: str) -> str:
    """
    Convert grouped evidence references into individually
    resolvable references.

    Examples:
        [E1, E2]       -> [E1] [E2]
        [E1, E2, E3]   -> [E1] [E2] [E3]
        (E1, E2)       -> [E1] [E2]
        [SAIB: E1, E2] -> [SAIB: E1] [E2]
        [AD: E1, E2]   -> [AD: E1] [E2]

    This normalizes citation formatting only.
    It does not establish whether the evidence supports
    the associated factual claim.
    """

    if not isinstance(answer, str):
        return answer

    # Normalize grouped square-bracket references.
    def replace_brackets(match):
        prefix = match.group("prefix") or ""

        ids = re.findall(
            r"E\d+",
            match.group("ids"),
            re.IGNORECASE,
        )

        if not ids:
            return match.group(0)

        first = f"[{prefix}{ids[0]}]"

        remaining = "".join(
            f" [{item}]"
            for item in ids[1:]
        )

        return first + remaining

    answer = re.sub(
        r"\[(?P<prefix>(?:SAIB|AD|AC)\s*:\s*)?"
        r"(?P<ids>E\d+(?:\s*,\s*E\d+)+)\]",
        replace_brackets,
        answer,
        flags=re.IGNORECASE,
    )

    # Normalize grouped parenthesis references.
    def replace_parentheses(match):
        ids = re.findall(
            r"E\d+",
            match.group(1),
            re.IGNORECASE,
        )

        return " ".join(
            f"[{item}]"
            for item in ids
        )

    answer = re.sub(
        r"\((E\d+(?:\s*,\s*E\d+)+)\)",
        replace_parentheses,
        answer,
        flags=re.IGNORECASE,
    )

    return answer


# ---------------------------------------------------------
# Main citation resolver
# ---------------------------------------------------------

def resolve_citations(answer: str, evidence: list[dict]) -> dict:
    """
    Resolve model-generated evidence IDs into trusted PDF citations.

    Supported formats:
        [E1]
        (E1)
        [SAIB: E1]
        [E1, E2]
        [E1] [E2]

    Validates:
        - Evidence IDs exist in retrieved evidence.
        - Existing PDF citations match retrieved sources.
        - Unresolved bracketed references are reported.

    Important:
        This validates citation provenance and formatting.
        It does not establish semantic support for a claim.
    """

    # -----------------------------------------------------
    # 1. Normalize grouped citations
    # -----------------------------------------------------

    answer = normalize_grouped_evidence_ids(answer)

    # -----------------------------------------------------
    # 2. Build evidence lookup
    # -----------------------------------------------------

    evidence_map = {
        f"E{index}": doc
        for index, doc in enumerate(evidence, start=1)
    }

    valid_ids = []
    invalid_ids = []
    invalid_source_citations = []

    valid_source_pages = {
        (
            str(doc.get("source", "Unknown source")).strip(),
            str(doc.get("page", "Unknown page")).strip(),
        )
        for doc in evidence
    }

    # -----------------------------------------------------
    # 3. Resolve evidence IDs
    # -----------------------------------------------------

    def replace_id(match):
        number = (
            match.group("bracket")
            or match.group("paren")
        )

        evidence_id = f"E{number}"

        doc = evidence_map.get(evidence_id)

        if doc is None:
            invalid_ids.append(evidence_id)
            return match.group(0)

        valid_ids.append(evidence_id)

        source = doc.get(
            "source",
            "Unknown source",
        )

        page = doc.get(
            "page",
            "Unknown page",
        )

        return f"[{source}, PDF p. {page}]"

    resolved_answer = EVIDENCE_ID_PATTERN.sub(
        replace_id,
        answer,
    )

    # -----------------------------------------------------
    # 4. Validate existing PDF citations
    # -----------------------------------------------------

    def validate_pdf_citation(match):
        source = match.group("source").strip()
        page = match.group("page").strip()

        if (source, page) not in valid_source_pages:
            invalid_source_citations.append(
                f"[{source}, PDF p. {page}]"
            )

        return match.group(0)

    resolved_answer = PDF_CITATION_PATTERN.sub(
        validate_pdf_citation,
        resolved_answer,
    )

    # -----------------------------------------------------
    # 5. Detect unresolved bracketed references
    # -----------------------------------------------------

    unresolved_references = []

    for match in UNRESOLVED_REFERENCE_PATTERN.finditer(
        resolved_answer
    ):
        reference = match.group(0)

        if PDF_CITATION_PATTERN.fullmatch(reference):
            continue

        unresolved_references.append(reference)

    # -----------------------------------------------------
    # 6. Prepare validation results
    # -----------------------------------------------------

    unique_valid_ids = sorted(
        set(valid_ids),
        key=lambda value: int(value[1:]),
    )

    unique_invalid_ids = sorted(
        set(invalid_ids),
        key=lambda value: int(value[1:]),
    )

    pdf_citation_count = len(
        PDF_CITATION_PATTERN.findall(resolved_answer)
    )

    citation_count = (
        len(valid_ids)
        + len(unique_invalid_ids)
    )

    has_citations = (
        len(valid_ids) > 0
        or pdf_citation_count > 0
    )

    all_valid = (
        has_citations
        and len(unique_invalid_ids) == 0
        and len(unresolved_references) == 0
        and len(invalid_source_citations) == 0
    )

    # -----------------------------------------------------
    # 7. Return result
    # -----------------------------------------------------

    return {
        "answer": resolved_answer,
        "citation_validation": {
            "citation_count": citation_count,
            "valid_evidence_ids": unique_valid_ids,
            "invalid_evidence_ids": unique_invalid_ids,
            "invalid_source_citations": invalid_source_citations,
            "unresolved_references": unresolved_references,
            "all_citations_valid": all_valid,
        },
    }
