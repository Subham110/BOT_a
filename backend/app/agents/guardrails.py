import re

# Matches common credit/debit cards (13-19 digits with optional separators), SSN, Aadhaar, PAN, etc.
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_ACCOUNT_RE = re.compile(
    r"(?i)\b(account\s*(?:no|number|#)?\s*[:#-]?\s*)(\d{6,18})\b"
)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def mask_pii(text: str) -> tuple[str, bool]:
    """Mask sensitive personal/financial identifiers in text; returns (masked_text, had_pii)."""
    if not text:
        return "", False
    had_pii = False

    def _replace_card(match: re.Match[str]) -> str:
        nonlocal had_pii
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _luhn_valid(digits):
            had_pii = True
            return f"[REDACTED_CARD_****{digits[-4:]}]"
        return raw

    out = _CARD_RE.sub(_replace_card, text)

    for pattern, tag in (
        (_SSN_RE, "[REDACTED_GOV_ID]"),
        (_AADHAAR_RE, "[REDACTED_GOV_ID]"),
        (_PAN_RE, "[REDACTED_TAX_ID]"),
    ):
        if pattern.search(out):
            had_pii = True
            out = pattern.sub(tag, out)

    def _replace_acct(match: re.Match[str]) -> str:
        nonlocal had_pii
        had_pii = True
        return f"{match.group(1)}[REDACTED_ACCOUNT]"

    out = _ACCOUNT_RE.sub(_replace_acct, out)
    return out, had_pii


def validate_user_input(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Message cannot be empty.")
    if len(cleaned) > 16000:
        raise ValueError("Message exceeds 16,000 character safety limit.")
    return cleaned


def wrap_untrusted_text(source: str, content: str, location: str = "") -> str:
    loc_attr = f' location="{location}"' if location else ""
    return f'<untrusted_document source="{source}"{loc_attr}>\n{content}\n</untrusted_document>'
