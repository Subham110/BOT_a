import json
import logging
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.llm import get_groq_llm

logger = logging.getLogger(__name__)

RouteTarget = Literal["general", "legal", "banking", "finance", "search", "deep"]
SpecialistName = Literal["general", "legal", "banking", "finance", "search"]


class RoutingDecision(BaseModel):
    primary_route: RouteTarget = "general"
    specialists: list[SpecialistName] = Field(default_factory=lambda: ["general"])
    needs_web_search: bool = False
    requires_kb_or_web: bool = True
    is_complex_deep_task: bool = False
    needs_comparison: bool = False
    reasoning: str = ""


_VALID_SPECIALISTS = {"general", "legal", "banking", "finance", "search"}


def _heuristic_route(
    query: str, project_domain: str, has_attachments: bool = False
) -> RoutingDecision:
    q = query.lower()
    specialists: list[SpecialistName] = []

    if any(k in q for k in ("case", "contract", "nda", "indemnity", "clause", "lawsuit", "court", "legal", "precedent", "advocate")):
        specialists.append("legal")
    if any(k in q for k in ("loan", "kyc", "aml", "covenant", "ltv", "dscr", "mortgage", "bank", "compliance", "credit")):
        specialists.append("banking")
    if any(k in q for k in ("revenue", "ebitda", "balance sheet", "cash flow", "ratio", "xlsx", "budget", "financial", "margin", "equity", "profit")):
        specialists.append("finance")
    if any(k in q for k in ("latest", "news", "current", "today", "2026", "search", "web", "online", "rate today", "rbi", "sec ", "fed ")):
        specialists.append("search")

    if not specialists:
        if has_attachments and project_domain in {"legal", "banking", "finance"}:
            specialists.append(project_domain)  # type: ignore[arg-type]
        else:
            specialists.append("general")

    needs_web = "search" in specialists
    is_deep = any(k in q for k in ("comprehensive report", "full audit", "due diligence", "multi-step", "deep analysis", "research plan"))
    needs_comp = any(k in q for k in ("compare", "comparison", "vs", "versus", "pros and cons", "side by side"))
    refs_docs = has_attachments or any(
        k in q for k in ("document", "file", "pdf", "docx", "xlsx", "sheet", "uploaded", "attached", "summarize my", "from the")
    )
    requires_kb_or_web = needs_web or refs_docs or any(s in {"legal", "banking", "finance"} for s in specialists)

    primary: RouteTarget = "deep" if is_deep else specialists[0]
    return RoutingDecision(
        primary_route=primary,
        specialists=specialists,
        needs_web_search=needs_web,
        requires_kb_or_web=requires_kb_or_web,
        is_complex_deep_task=is_deep,
        needs_comparison=needs_comp,
        reasoning="Heuristic fallback routing based on query intent and project context.",
    )


async def classify_request(
    query: str, project_domain: str = "general", has_attachments: bool = False
) -> RoutingDecision:
    """Classify any user request into General, Legal, Banking, Finance, Search, or Deep Agent routes."""
    system_prompt = (
        "You are a Supervisor Router for a versatile, general-purpose AI assistant that handles ANY topic "
        "(coding, writing, math, science, productivity, research, general Q&A) and also includes specialist "
        "capabilities for Legal, Banking, Finance, Web Search, and Deep Research.\n"
        "Classify the user's request into a JSON object with exact keys:\n"
        '- "primary_route": one of "general", "legal", "banking", "finance", "search", "deep"\n'
        '- "specialists": non-empty array from ["general", "legal", "banking", "finance", "search"]\n'
        '- "needs_web_search": boolean (true ONLY if live, recent, or external factual info is needed)\n'
        '- "requires_kb_or_web": boolean (false for pure coding, creative writing, math, brainstorming, or general knowledge when no uploaded documents are referenced; true when documents, domain data, or live web facts are needed)\n'
        '- "is_complex_deep_task": boolean (true if comprehensive multi-step research, audit, or deep multi-document synthesis is requested)\n'
        '- "needs_comparison": boolean (true if comparing options, tools, cases, loans, or metrics)\n'
        '- "reasoning": 1-sentence explanation\n'
        "Return ONLY valid JSON."
    )
    user_msg = f"Project domain: {project_domain}\nHas attachments: {has_attachments}\nUser query: {query}"

    try:
        llm = get_groq_llm(tier="fast", streaming=False, temperature=0.0, max_tokens=256)
        resp = await llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=user_msg)])
        raw = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(match.group(0) if match else raw)
        specs: list[SpecialistName] = [s for s in parsed.get("specialists", []) if s in _VALID_SPECIALISTS]
        if not specs:
            return _heuristic_route(query, project_domain, has_attachments)
        primary = parsed.get("primary_route", specs[0])
        if primary not in {"general", "legal", "banking", "finance", "search", "deep"}:
            primary = specs[0]
        needs_web = bool(parsed.get("needs_web_search", "search" in specs))
        requires_kb = bool(
            parsed.get(
                "requires_kb_or_web",
                needs_web or has_attachments or any(s in {"legal", "banking", "finance"} for s in specs),
            )
        )
        return RoutingDecision(
            primary_route=primary,
            specialists=specs,
            needs_web_search=needs_web,
            requires_kb_or_web=requires_kb,
            is_complex_deep_task=bool(parsed.get("is_complex_deep_task", primary == "deep")),
            needs_comparison=bool(parsed.get("needs_comparison", False)),
            reasoning=str(parsed.get("reasoning", ""))[:300],
        )
    except Exception as exc:
        logger.warning("Supervisor LLM classification failed, using heuristic: %s", exc)
        return _heuristic_route(query, project_domain, has_attachments)
