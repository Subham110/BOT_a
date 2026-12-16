import re
from typing import Any

from app.memory.pii_scrubber import scrub_memory_candidate

_CONFIDENTIAL_TERMS_RE = re.compile(
    r"\b(confidential|privileged|nda|non-disclosure|attorney-client|trade secret|proprietary|"
    r"internal only|ssn|aadhaar|pan card|passport|account number|client name|salary|medical)\b",
    re.IGNORECASE,
)

_HIGH_STAKES_RE = re.compile(
    r"\b(recommend|recommendation|should i sign|should we approve|legal opinion|draft (?:a |the )?(?:contract|letter|notice|memo|agreement)|"
    r"final decision|approve loan|reject loan|file lawsuit|settlement offer|investment advice)\b",
    re.IGNORECASE,
)


def check_sensitive_web_search(query: str) -> tuple[bool, str]:
    _, had_pii = scrub_memory_candidate(query)
    if had_pii:
        return True, "The web search query appears to contain sensitive personal or financial identifiers."
    match = _CONFIDENTIAL_TERMS_RE.search(query)
    if match:
        return True, f"The web search query references potentially confidential content ('{match.group(0)}')."
    return False, ""


def check_high_stakes_recommendation(query: str, blocks: list[dict[str, Any]]) -> tuple[bool, str]:
    if _HIGH_STAKES_RE.search(query):
        return True, "The assistant is about to deliver a high-stakes legal/financial recommendation or generated document."
    for blk in blocks:
        if blk.get("type") == "comparison" and blk.get("verdict"):
            if any(k in query.lower() for k in ("approve", "sign", "recommend", "invest", "settle")):
                return True, "A binding recommendation or verdict is ready for human review."
    return False, ""


def check_low_confidence_or_conflict(
    *,
    confidence_level: str,
    conflicts_detected: bool,
    has_kb_chunks: bool,
    has_web_results: bool,
) -> tuple[bool, str]:
    if conflicts_detected:
        return True, "Retrieved sources contain conflicting statements that require human review."
    return False, ""
