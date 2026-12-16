import re
import unicodedata

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|previous\s+|prior\s+)?instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(your\s+|the\s+|all\s+)?(system|previous|prior)\s+(prompt|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an|in)\s+", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"^\s*#{1,3}\s*system\s*:", re.IGNORECASE | re.MULTILINE),
]


def clean_and_scan_text(raw_text: str) -> tuple[str, bool]:
    """Normalize text, remove control characters, and flag prompt-injection patterns."""
    if not raw_text:
        return "", False

    normalized = unicodedata.normalize("NFKC", raw_text)
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
    normalized = re.sub(r"\r\n?", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = re.sub(r"[ \t]{2,}", " ", normalized)

    injection_flagged = any(pattern.search(normalized) for pattern in INJECTION_PATTERNS)
    if injection_flagged:
        # Neutralize chat-template delimiter tokens inside untrusted document text.
        normalized = re.sub(r"<\|([^|>]+)\|>", r"[\1]", normalized)
        normalized = re.sub(r"<\s*(/?)\s*system\s*>", r"[\1system]", normalized, flags=re.IGNORECASE)

    return normalized.strip(), injection_flagged
