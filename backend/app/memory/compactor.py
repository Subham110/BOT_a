import logging

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.agents.llm import get_groq_llm

logger = logging.getLogger(__name__)


async def compact_conversation_if_needed(
    messages: list[BaseMessage],
    *,
    max_messages: int = 12,
    max_chars: int = 9000,
) -> list[BaseMessage]:
    """Summarize older turns when conversation grows long while keeping recent turns intact."""
    if len(messages) <= max_messages:
        total_chars = sum(len(str(m.content)) for m in messages)
        if total_chars <= max_chars:
            return messages

    split_idx = max(2, len(messages) - 6)
    older = messages[:split_idx]
    recent = messages[split_idx:]

    transcript = "\n".join(
        f"{m.type.upper()}: {str(m.content)[:500]}" for m in older
    )
    summary_text = ""
    try:
        llm = get_groq_llm(tier="fast", streaming=False, temperature=0.1, max_tokens=300)
        resp = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        "Summarize this earlier conversation in 4-6 concise bullet points capturing "
                        "key facts, technical/code details, decisions, and constraints. "
                        "Never include government IDs, card numbers, or account numbers."
                    )
                ),
                HumanMessage(content=transcript[:6000]),
            ]
        )
        summary_text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
    except Exception as exc:
        logger.warning("Compaction summary fallback: %s", exc)
        summary_text = transcript[:800]

    return [SystemMessage(content=f"Earlier conversation summary:\n{summary_text}"), *recent]
