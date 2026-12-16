import re

from app.agents.guardrails import mask_pii

_PASSPORT_RE = re.compile(r"(?i)\b(passport\s*(?:no|number|#)?\s*[:#-]?\s*)([A-Z0-9]{6,12})\b")
_ROUTING_RE = re.compile(r"(?i)\b(routing\s*(?:no|number|#)?\s*[:#-]?\s*)(\d{9})\b")
_GOV_ID_KEYWORDS_RE = re.compile(
    r"(?i)\b(ssn|social\s+security|aadhaar|pan\s*card|tax\s*id|tin|ein|national\s*id|driver'?s?\s*license)\s*(?:no|number|is|:|#)?\s*([A-Z0-9-]{4,20})\b"
)


def scrub_memory_candidate(text: str) -> tuple[str | None, bool]:
    """
    Ensure sensitive identifiers (government IDs, card numbers, account/routing numbers)
    are NEVER stored in long-term memory.
    Returns (safe_text_or_none_if_rejected, had_sensitive_pii).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return None, False

    masked, had_basic_pii = mask_pii(cleaned)
    had_extra = False

    for pat, repl in (
        (_PASSPORT_RE, r"\1[REDACTED_ID]"),
        (_ROUTING_RE, r"\1[REDACTED_ROUTING]"),
        (_GOV_ID_KEYWORDS_RE, r"\1 [REDACTED_ID]"),
    ):
        if pat.search(masked):
            had_extra = True
            masked = pat.sub(repl, masked)

    had_pii = had_basic_pii or had_extra
    if had_pii:
        # If after removing redaction tags nothing meaningful remains, reject storage entirely.
        without_tags = re.sub(r"\[REDACTED[^\]]*\]", "", masked).strip(" .,:;-")
        if len(without_tags) < 12:
            return None, True
    return masked, had_pii
