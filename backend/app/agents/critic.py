import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.harness import AgentHarness
from app.agents.llm import get_groq_llm
from app.schemas.response_blocks import ConfidenceBlock, DisclaimerBlock

logger = logging.getLogger(__name__)

_DISCLAIMERS = {
    "legal": "Legal Notice: This analysis is informational only and does not constitute formal legal advice or an attorney-client relationship. Verify citations with qualified counsel.",
    "banking": "Banking & Compliance Notice: Verify loan covenants, regulatory thresholds, and KYC checks against your institution's official policy before execution.",
    "finance": "Financial Notice: Figures and ratios depend on uploaded source data and should be reviewed by a qualified financial professional prior to investment or reporting decisions.",
}


async def verify_groundedness(
    *,
    query: str,
    domain: str,
    blocks: list[dict[str, Any]],
    evidence: dict[str, Any],
    harness: AgentHarness,
    requires_kb_or_web: bool = True,
    specialists: list[str] | None = None,
) -> tuple[ConfidenceBlock, DisclaimerBlock | None, bool]:
    """Critic/Verifier checks groundedness when sources are used and skips domain disclaimers for general chat."""
    await harness.emit_activity("critic", "Verifying answer quality and groundedness...")

    kb_chunks = evidence.get("kb_chunks", [])
    web_results = evidence.get("web_results", [])
    kb_conf = evidence.get("kb_confidence", "low")
    active_specs = set(specialists or [])
    is_regulated_domain = domain in _DISCLAIMERS or bool(active_specs & set(_DISCLAIMERS))

    # Direct general reasoning/coding/writing answers do not depend on project KB chunks
    if not requires_kb_or_web and not kb_chunks and not web_results:
        conf_block = ConfidenceBlock(
            level="high",
            score=0.88,
            rationale="Direct general-purpose response (no external document lookup required).",
        )
        disc_block = (
            DisclaimerBlock(domain=domain, text=_DISCLAIMERS[domain])
            if domain in _DISCLAIMERS
            else None
        )
        return conf_block, disc_block, False

    base_score = 0.85 if kb_conf == "high" else (0.62 if kb_conf == "medium" else 0.35)
    if not kb_chunks and web_results:
        base_score = 0.65
    elif not kb_chunks and not web_results:
        base_score = 0.35

    conflicts_detected = False
    rationale = (
        f"Grounded in {len(kb_chunks)} project document excerpt(s) and {len(web_results)} web result(s)."
    )

    if kb_chunks or web_results:
        try:
            llm = get_groq_llm(tier="fast", streaming=False, temperature=0.0, max_tokens=200)
            draft_preview = json.dumps(blocks[:3], ensure_ascii=False)[:1800]
            evidence_preview = (evidence.get("kb_context") or "")[:1800]
            prompt = (
                "Check if the draft answer is grounded in the evidence and whether sources conflict.\n"
                'Return ONLY valid JSON: {"grounded": bool, "conflicts": bool, "score": float (0.0-1.0), "rationale": "1 short sentence"}.'
            )
            resp = await harness.run_with_retry(
                "critic_verify",
                lambda: llm.ainvoke(
                    [
                        SystemMessage(content=prompt),
                        HumanMessage(content=f"Question: {query}\n\nDraft: {draft_preview}\n\nEvidence: {evidence_preview}"),
                    ]
                ),
                retries=1,
                timeout=20.0,
                payload_for_guard={"q": query[:80]},
            )
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                score = max(0.0, min(1.0, float(data.get("score", base_score))))
                if not data.get("grounded", True):
                    score = min(score, 0.45)
                conflicts_detected = bool(data.get("conflicts", False))
                base_score = score
                if data.get("rationale"):
                    rationale = str(data["rationale"])[:240]
        except Exception as exc:
            logger.info("Critic fast check fell back to deterministic scoring: %s", exc)

    level = "high" if base_score >= 0.75 else ("medium" if base_score >= 0.45 else "low")
    conf_block = ConfidenceBlock(level=level, score=round(base_score, 2), rationale=rationale)

    disc_domain = next((s for s in active_specs if s in _DISCLAIMERS), domain)
    disc_block = (
        DisclaimerBlock(domain=disc_domain, text=_DISCLAIMERS[disc_domain])
        if is_regulated_domain and disc_domain in _DISCLAIMERS
        else None
    )
    return conf_block, disc_block, conflicts_detected
