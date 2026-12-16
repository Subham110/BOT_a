import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import AsyncQdrantClient

from app.agents.llm import get_groq_llm
from app.core.redis_client import RedisCache
from app.memory.pii_scrubber import scrub_memory_candidate
from app.memory.qdrant_memory import search_memories, upsert_memory
from app.schemas.memory import MemoryRecord, MemoryType

logger = logging.getLogger(__name__)

_VALID_MEMORY_TYPES: set[str] = {"semantic", "episodic", "procedural"}


class MemoryManager:
    """Extracts, scrubs PII, deduplicates/merges, and persists long-term memories."""

    def __init__(self, qdrant: AsyncQdrantClient, cache: RedisCache | None = None) -> None:
        self.qdrant = qdrant
        self.cache = cache

    async def extract_candidates(
        self, *, user_message: str, assistant_summary: str, domain: str
    ) -> list[dict[str, Any]]:
        prompt = (
            f"Extract durable long-term memories from this {domain} chat turn.\n"
            "Classify each memory as:\n"
            '- "semantic": durable user/client facts, case context, preferences, domain constraints\n'
            '- "episodic": key decisions or outcomes from this chat\n'
            '- "procedural": preferred output style, workflow, or formatting rules\n'
            "CRITICAL: NEVER extract government IDs, SSNs, Aadhaar/PAN, credit card numbers, or bank account numbers.\n"
            'Return ONLY valid JSON: {"memories": [{"memory_type": "...", "content": "...", "confidence": 0.85}]}.\n'
            'If nothing durable should be saved, return {"memories": []}.'
        )
        try:
            llm = get_groq_llm(tier="fast", streaming=False, temperature=0.0, max_tokens=400)
            resp = await llm.ainvoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(
                        content=f"User: {user_message[:1200]}\nAssistant: {assistant_summary[:1200]}"
                    ),
                ]
            )
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return []
            data = json.loads(match.group(0))
            out: list[dict[str, Any]] = []
            for item in data.get("memories", []):
                mtype = str(item.get("memory_type", "semantic")).lower()
                if mtype not in _VALID_MEMORY_TYPES:
                    mtype = "semantic"
                raw_content = str(item.get("content", "")).strip()
                safe_content, had_pii = scrub_memory_candidate(raw_content)
                if not safe_content:
                    logger.info("Rejected memory candidate containing only sensitive PII")
                    continue
                conf = max(0.3, min(1.0, float(item.get("confidence", 0.75))))
                out.append(
                    {
                        "memory_type": mtype,
                        "content": safe_content,
                        "confidence": conf,
                        "had_pii_scrubbed": had_pii,
                    }
                )
            return out[:4]
        except Exception as exc:
            logger.warning("Memory extraction skipped: %s", exc)
            return []

    async def save_or_merge_candidate(
        self,
        *,
        user_id: str,
        project_id: str,
        source_chat_id: str,
        memory_type: MemoryType,
        content: str,
        confidence: float,
    ) -> tuple[MemoryRecord | None, bool]:
        """
        Save or deduplicate/merge a single memory candidate.
        Returns (saved_record, was_overwrite_or_merge).
        """
        safe_content, _ = scrub_memory_candidate(content)
        if not safe_content:
            return None, False

        existing = await search_memories(
            qdrant=self.qdrant,
            cache=self.cache,
            user_id=user_id,
            project_id=project_id,
            query=safe_content,
            memory_type=memory_type,
            top_k=2,
        )

        if existing and existing[0].score is not None and existing[0].score >= 0.85:
            target = existing[0]
            merged_content = safe_content
            if target.content.lower() != safe_content.lower():
                merged_content = await self._merge_texts(target.content, safe_content)
                merged_content, _ = scrub_memory_candidate(merged_content)
                if not merged_content:
                    merged_content = target.content

            new_conf = min(1.0, max(target.confidence, confidence) + 0.05)
            saved = await upsert_memory(
                qdrant=self.qdrant,
                cache=self.cache,
                user_id=user_id,
                project_id=project_id,
                memory_type=memory_type,
                content=merged_content,
                confidence=round(new_conf, 2),
                source_chat_id=source_chat_id or target.source_chat_id,
                memory_id=target.id,
                created_at=target.created_at,
            )
            return saved, True

        saved = await upsert_memory(
            qdrant=self.qdrant,
            cache=self.cache,
            user_id=user_id,
            project_id=project_id,
            memory_type=memory_type,
            content=safe_content,
            confidence=round(confidence, 2),
            source_chat_id=source_chat_id,
        )
        return saved, False

    async def _merge_texts(self, old_text: str, new_text: str) -> str:
        try:
            llm = get_groq_llm(tier="fast", streaming=False, temperature=0.0, max_tokens=150)
            resp = await llm.ainvoke(
                [
                    SystemMessage(
                        content="Merge these two memory statements into one concise, accurate sentence without losing details or adding PII."
                    ),
                    HumanMessage(content=f"Existing: {old_text}\nNew: {new_text}"),
                ]
            )
            merged = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
            return merged[:500] or new_text
        except Exception:
            return new_text

    async def process_turn_background(
        self,
        *,
        user_id: str,
        project_id: str,
        chat_id: str,
        user_message: str,
        assistant_summary: str,
        domain: str,
    ) -> list[MemoryRecord]:
        candidates = await self.extract_candidates(
            user_message=user_message,
            assistant_summary=assistant_summary,
            domain=domain,
        )
        saved_all: list[MemoryRecord] = []
        for cand in candidates:
            rec, _ = await self.save_or_merge_candidate(
                user_id=user_id,
                project_id=project_id,
                source_chat_id=chat_id,
                memory_type=cand["memory_type"],
                content=cand["content"],
                confidence=cand["confidence"],
            )
            if rec:
                saved_all.append(rec)
        return saved_all
