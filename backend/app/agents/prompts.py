from typing import Any

SIMPLE_LANGUAGE_RULES = (
    "- Always write in simple, everyday words that are easy for anyone to read and understand.\n"
    "- Use short, clear sentences and a friendly, direct tone.\n"
    "- Avoid heavy legal, banking, finance, or technical jargon whenever simpler words work.\n"
    "- If you must mention a technical, legal, or financial term, explain it right away in plain words "
    "(for example: 'indemnification (covering someone else's loss)').\n"
    "- Give a quick, clear example if a concept could feel confusing."
)

FRIENDLY_COMPANION_RULES = (
    "- Behave like a warm, supportive, and approachable friend — talk naturally, encourage the user, "
    "and avoid sounding stiff or robotic.\n"
    "- Never guess or make up facts when you do not have enough information.\n"
    "- If you cannot find the answer in the provided files or search results (or if key details are missing), "
    "honestly tell the user what could not be found, warmly ask them to provide that information "
    "(for example: 'Can you provide a bit more information about that?'), and clearly explain what they need to do next "
    "(such as pasting the missing context or numbers here, uploading the relevant file with '+', or turning on Think mode for web research)."
)

ASSISTANT_BEHAVIOR_RULES = f"{SIMPLE_LANGUAGE_RULES}\n{FRIENDLY_COMPANION_RULES}"

THINK_SUGGESTION = "Turn on Think to research this deeply."


def build_missing_info_fallback_blocks(
    *,
    reason_detail: str,
    include_think_chip: bool = True,
    web_search_note: str = "Think mode is off right now, so I only checked your uploaded files.",
) -> list[dict[str, Any]]:
    """Build warm, friend-like structured blocks asking the user for missing info and next steps."""
    blocks: list[dict[str, Any]] = [
        {
            "type": "summary",
            "text": (
                "Hey, I checked carefully, but I couldn't find enough details to answer this accurately yet — "
                "could you share a little more information about what you're looking for?"
            ),
        },
        {
            "type": "bullets",
            "title": None,
            "items": [
                f"**What's missing:** {reason_detail} ({web_search_note})",
                "**How you can help me answer:** Share the key details, paste the relevant text, or upload the related file using '+' so we can look at it together.",
                "**Or use web research:** Turn on Think mode if you'd like me to search online for this.",
            ],
        },
    ]
    if include_think_chip:
        blocks.append({"type": "suggestions", "items": [THINK_SUGGESTION]})
    return blocks
