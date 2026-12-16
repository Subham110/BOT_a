import hashlib
import json
import logging
import time
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from redis.asyncio import Redis

from app.core.config import get_settings
from app.core.scope import get_workspace_user_id

logger = logging.getLogger(__name__)


def make_cache_key(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


async def get_redis(request: Request) -> Redis:
    return request.app.state.redis


class RedisCache:
    """Typed Redis cache helpers for embeddings, retrieval, and web search."""

    def __init__(self, redis: Redis):
        self.redis = redis

    async def get_json(self, key: str) -> Any | None:
        try:
            raw = await self.redis.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis get_json failed: %s", exc)
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int = 3600) -> None:
        try:
            await self.redis.set(key, json.dumps(value), ex=ttl_seconds)
        except Exception as exc:
            logger.warning("Redis set_json failed: %s", exc)

    async def mget_json(self, keys: list[str]) -> list[Any | None]:
        if not keys:
            return []
        try:
            raw_list = await self.redis.mget(keys)
            return [json.loads(r) if r is not None else None for r in raw_list]
        except Exception as exc:
            logger.warning("Redis mget_json failed: %s", exc)
            return [None] * len(keys)

    async def mset_json(self, items: dict[str, Any], ttl_seconds: int = 3600) -> None:
        if not items:
            return
        try:
            async with self.redis.pipeline(transaction=False) as pipe:
                for key, val in items.items():
                    pipe.set(key, json.dumps(val), ex=ttl_seconds)
                await pipe.execute()
        except Exception as exc:
            logger.warning("Redis mset_json failed: %s", exc)

    async def invalidate_prefix(self, prefix: str) -> int:
        deleted = 0
        try:
            cursor = 0
            while True:
                cursor, keys = await self.redis.scan(cursor=cursor, match=f"{prefix}*", count=200)
                if keys:
                    deleted += await self.redis.delete(*keys)
                if cursor == 0:
                    break
        except Exception as exc:
            logger.warning("Redis invalidate_prefix failed: %s", exc)
        return deleted

    async def save_scratchpad_file(
        self, run_key: str, filename: str, content: str, ttl_seconds: int = 3600
    ) -> None:
        """Store an intermediate note/file inside a TTL-scoped research scratchpad hash."""
        try:
            await self.redis.hset(run_key, filename, content)
            await self.redis.expire(run_key, ttl_seconds)
        except Exception as exc:
            logger.warning("Redis save_scratchpad_file failed: %s", exc)

    async def load_scratchpad(self, run_key: str) -> dict[str, str]:
        """Return all virtual workspace scratchpad files for a research run."""
        try:
            raw = await self.redis.hgetall(run_key)
            return dict(raw or {})
        except Exception as exc:
            logger.warning("Redis load_scratchpad failed: %s", exc)
            return {}


async def enforce_rate_limit(
    request: Request,
    user_id: str,
    *,
    limit: int,
    scope: str = "default",
) -> None:
    """Sliding-window per-minute rate limiter backed by Redis."""
    if limit <= 0:
        return

    redis: Redis = request.app.state.redis
    client_ip = request.client.host if request.client else "unknown"
    bucket = int(time.time() // 60)
    key = f"rl:{scope}:{user_id}:{client_ip}:{bucket}"
    try:
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, 70)
        if count > limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded for {scope} requests. Please wait a moment and retry.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Rate limiter skipped due to Redis error: %s", exc)


async def rate_limit_dependency(
    request: Request,
    user_id: str = Depends(get_workspace_user_id),
) -> None:
    """Default per-minute rate limiter backed by Redis."""
    settings = get_settings()
    await enforce_rate_limit(
        request,
        user_id,
        limit=settings.rate_limit_requests_per_minute,
        scope="default",
    )
