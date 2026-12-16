import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.harness import AgentHarness
from app.agents.llm import get_groq_llm
from app.schemas.response_blocks import SuggestionsBlock

logger = logging.getLogger(__name__)


async def generate_suggestions(
    *,
    query: str,
    summary_text: str,
    domain: str,
    harness: AgentHarness,
) -> SuggestionsBlock:
    """Suggestion Agent proposes actionable next steps and follow-up questions."""
    await harness.emit_activity("suggest", "Generating recommended follow-ups...")

    fallback = [
        "Show the main points in a simple table",
        "Give me clear next steps",
        "Explain the most important part simply",
    ]
    try:
        llm = get_groq_llm(tier="fast", streaming=False, temperature=0.3, max_tokens=200)
        prompt = (
            f"You are a Suggestion Agent for a helpful AI assistant (active context: {domain}). "
            "Given the user's question and assistant summary, suggest 3 short follow-up questions "
            "or next actions written in simple, easy-to-understand everyday words (each under 12 words).\n"
            'Return ONLY valid JSON: {"items": ["...", "...", "..."]}.'
        )
        resp = await harness.run_with_retry(
            "suggestion_agent",
            lambda: llm.ainvoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=f"Question: {query}\nSummary: {summary_text[:400]}"),
                ]
            ),
            retries=1,
            timeout=15.0,
            payload_for_guard={"q": query[:80]},
        )
        raw = resp.content if isinstance(resp.content, str) else str(resp.content)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            items = [str(x).strip() for x in data.get("items", []) if str(x).strip()][:4]
            if items:
                return SuggestionsBlock(items=items)
    except Exception as exc:
        logger.info("Suggestion agent using fallback suggestions: %s", exc)

    return SuggestionsBlock(items=fallback)
