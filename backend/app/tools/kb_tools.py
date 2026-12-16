from typing import Any, Literal

from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient

from app.agents.guardrails import wrap_untrusted_text
from app.core.config import get_settings
from app.core.redis_client import RedisCache
from app.rag.retriever import fetch_file_excerpts, retrieve_project_chunks
from app.schemas.common import DomainType
from app.tools.registry import ToolSpec


class KBSearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    domain: DomainType | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    rerank_top_n: int | None = Field(default=None, ge=1, le=15)
    search_mode: Literal["semantic", "hybrid"] = "semantic"
    file_ids: list[str] | None = None


def make_kb_search_tool(
    *, qdrant: AsyncQdrantClient, cache: RedisCache, user_id: str, project_id: str
) -> ToolSpec:
    async def _run(args: KBSearchArgs) -> dict[str, Any]:
        settings = get_settings()
        res = await retrieve_project_chunks(
            qdrant=qdrant,
            cache=cache,
            user_id=user_id,
            project_id=project_id,
            query=args.query,
            domain=args.domain,
            top_k=args.top_k or settings.fast_top_k,
            rerank_top_n=args.rerank_top_n or settings.rerank_top_n,
            search_mode=args.search_mode,
            file_ids=args.file_ids,
        )
        chunks = list(res.chunks)
        confidence = res.confidence
        confidence_score = res.confidence_score

        # If files were explicitly attached and semantic query overlap scored low (e.g. broad
        # "main points / deduplicate / exact file details" prompts), sample directly from those files.
        if args.file_ids and (not chunks or confidence_score < settings.confidence_threshold):
            sampled = await fetch_file_excerpts(
                qdrant=qdrant,
                user_id=user_id,
                project_id=project_id,
                file_ids=args.file_ids,
                per_file_limit=4,
            )
            if sampled:
                seen_ids = {c.chunk_id for c in chunks}
                for sc in sampled:
                    if sc.chunk_id not in seen_ids:
                        chunks.append(sc)
                confidence = "high"
                confidence_score = max(confidence_score, 0.85)

        formatted = [
            wrap_untrusted_text(c.file_name, c.text, c.page_or_sheet) for c in chunks
        ]
        return {
            "confidence": confidence,
            "confidence_score": confidence_score,
            "search_mode": res.search_mode,
            "cached": res.cached,
            "chunks": [c.model_dump() for c in chunks],
            "context": "\n\n".join(formatted),
        }

    return ToolSpec(
        name="search_knowledge_base",
        description="Search over the active project's uploaded documents in Qdrant.",
        args_schema=KBSearchArgs,
        handler=_run,
        allowed_domains=("all",),
        timeout_seconds=25.0,
    )
