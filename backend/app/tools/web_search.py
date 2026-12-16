import asyncio
import logging
from typing import Any

from ddgs import DDGS
from pydantic import BaseModel, Field
from tavily import AsyncTavilyClient

from app.agents.guardrails import mask_pii
from app.core.config import get_settings
from app.core.redis_client import RedisCache, make_cache_key
from app.tools.registry import ToolSpec

logger = logging.getLogger(__name__)


class WebSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    max_results: int = Field(default=5, ge=1, le=10)


def _ddg_search_sync(query: str, max_results: int) -> list[dict[str, str]]:
    with DDGS() as ddgs:
        raw = list(ddgs.text(query, max_results=max_results))
    results: list[dict[str, str]] = []
    for item in raw:
        results.append(
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("href", "") or item.get("url", "")),
                "snippet": str(item.get("body", "") or item.get("snippet", "")),
            }
        )
    return results


async def run_web_search(query: str, max_results: int = 5, cache: RedisCache | None = None) -> dict[str, Any]:
    settings = get_settings()
    safe_query, _ = mask_pii(query)
    provider = settings.web_search_provider
    if provider == "tavily" and not settings.tavily_api_key:
        logger.warning("WEB_SEARCH_PROVIDER=tavily but TAVILY_API_KEY missing; falling back to duckduckgo")
        provider = "duckduckgo"

    cache_key = make_cache_key(f"web:{provider}", safe_query, max_results)
    if cache is not None:
        cached = await cache.get_json(cache_key)
        if isinstance(cached, dict):
            return {**cached, "cached": True}

    results: list[dict[str, str]] = []
    if provider == "tavily":
        client = AsyncTavilyClient(api_key=settings.tavily_api_key)
        resp = await client.search(query=safe_query, max_results=max_results)
        for item in resp.get("results", []):
            results.append(
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("url", "")),
                    "snippet": str(item.get("content", ""))[:600],
                }
            )
    else:
        results = await asyncio.to_thread(_ddg_search_sync, safe_query, max_results)

    payload = {"provider": provider, "query": safe_query, "results": results, "cached": False}
    if cache is not None and results:
        await cache.set_json(cache_key, payload, ttl_seconds=1800)
    return payload


def make_web_search_tool(cache: RedisCache | None = None) -> ToolSpec:
    async def _run(args: WebSearchArgs) -> dict[str, Any]:
        return await run_web_search(args.query, args.max_results, cache=cache)

    return ToolSpec(
        name="web_search",
        description="Search the live web using DuckDuckGo or Tavily (controlled by WEB_SEARCH_PROVIDER).",
        args_schema=WebSearchArgs,
        handler=_run,
        allowed_domains=("all",),
        timeout_seconds=20.0,
    )
