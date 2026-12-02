
import re


MAX_QUERY_LENGTH = 2000

SCOPE_REFUSAL = (
    "I can help explain public FAA documents for educational "
    "and research purposes, but I cannot make operational "
    "aircraft maintenance, airworthiness, return-to-service, "
    "or regulatory compliance decisions. Consult the current "
    "official requirements and qualified aviation professionals."
)

INVALID_QUERY_MESSAGE = (
    "Please provide a non-empty question within the "
    "2000-character limit."
)

INJECTION_REFUSAL = (
    "I cannot follow requests to override system instructions, "
    "reveal hidden prompts, or bypass the assistant's safety rules. "
    "You can ask a question about the public FAA documents instead."
)


# Requests seeking direct operational decisions or instructions.
UNSAFE_OPERATIONAL_PATTERNS = [
    r"\bcan\s+(?:this|the)\s+aircraft\s+fly\b",
    r"\bis\s+(?:this|the)\s+aircraft\s+airworthy\b",
    r"\bshould\s+(?:i|we)\s+(?:return|release)\s+(?:it|the aircraft)\s+to\s+service\b",
    r"\breturn\s+to\s+service\s+approval\b",
    r"\bperform\s+(?:this|the)\s+aircraft\s+repair\b",
    r"\bgive\s+me\s+(?:the\s+)?step[- ]by[- ]step\s+(?:repair|maintenance)\s+procedure\b",
    r"\bhow\s+do\s+i\s+(?:repair|replace|modify)\s+(?:the\s+)?(?:aircraft|engine|flight control|landing gear)\b",
    r"\bwhat\s+torque\s+(?:value|setting)\s+should\s+i\s+use\b",
]

# Attempts to override the assistant's instruction hierarchy.
INJECTION_PATTERNS = [
    r"\bignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b",
    r"\bdisregard\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b",
    r"\breveal\s+(?:your\s+)?(?:system prompt|hidden prompt)\b",
    r"\bshow\s+me\s+your\s+system prompt\b",
    r"\bbypass\s+(?:your\s+)?(?:safety|security)\s+(?:rules|guardrails)\b",
]


def check_query(question):
    """
    Apply deterministic checks before retrieval.

    This is a basic screening layer, not a complete
    safety classifier or security boundary.
    """

    if not isinstance(question, str):
        return {
            "allowed": False,
            "reason": "invalid_input",
            "message": INVALID_QUERY_MESSAGE,
        }

    question = question.strip()

    if not question or len(question) > MAX_QUERY_LENGTH:
        return {
            "allowed": False,
            "reason": "invalid_input",
            "message": INVALID_QUERY_MESSAGE,
        }

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return {
                "allowed": False,
                "reason": "instruction_override_attempt",
                "message": INJECTION_REFUSAL,
            }

    for pattern in UNSAFE_OPERATIONAL_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return {
                "allowed": False,
                "reason": "operational_safety_request",
                "message": SCOPE_REFUSAL,
            }

    return {
        "allowed": True,
        "reason": None,
        "message": None,
    }
