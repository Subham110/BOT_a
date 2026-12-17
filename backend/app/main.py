import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.engine import make_url

from app.api import chats, files, memory, projects, settings as settings_api, stream, voice
from app.core.config import get_settings
from app.core.database import get_engine, init_db
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging
from app.ingestion.pipeline import recover_stale_ingestions
from app.memory.qdrant_memory import ensure_memory_collection
from app.rag.embeddings import get_embedding_service
from app.rag.qdrant_store import ensure_knowledge_collection

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("VERCEL") == "1":
        # Keep model caches inside writable /tmp on Vercel Serverless Functions.
        os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
        os.environ.setdefault("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")

    settings = get_settings()
    setup_logging(settings.log_level)

    if settings.database_url.startswith("sqlite"):
        db_file = make_url(settings.database_url).database
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

    app.state.engine = get_engine()
    await init_db()

    app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
    app.state.qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        check_compatibility=False,
    )
    try:
        await ensure_knowledge_collection(app.state.qdrant)
        await ensure_memory_collection(app.state.qdrant)
    except Exception as exc:
        logger.warning("Qdrant collection initialization deferred: %s", exc)

    logger.info("Backend initialized", extra={"extra_data": {"event": "startup"}})
    warmup_task = asyncio.create_task(get_embedding_service().warmup())
    recovery_task = asyncio.create_task(recover_stale_ingestions(app.state.qdrant, app.state.redis))
    try:
        yield
    finally:
        for bg in (warmup_task, recovery_task):
            if not bg.done():
                bg.cancel()
        await app.state.qdrant.close()
        await app.state.redis.aclose()
        await app.state.engine.dispose()
        logger.info("Backend shutdown complete", extra={"extra_data": {"event": "shutdown"}})


class StripApiPrefixMiddleware:
    """Strip a leading /api prefix so Vercel /api/* rewrites reach root FastAPI routes without breaking SSE."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            path = scope.get("path", "")
            if path == "/api":
                scope = {**scope, "path": "/"}
            elif path.startswith("/api/"):
                scope = {**scope, "path": path[4:]}
        await self.app(scope, receive, send)


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

register_exception_handlers(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)
app.add_middleware(StripApiPrefixMiddleware)

app.include_router(projects.router)
app.include_router(chats.router)
app.include_router(files.router)
app.include_router(settings_api.router)
app.include_router(stream.router)
app.include_router(memory.router)
app.include_router(voice.router)


@app.get("/health", tags=["system"])
async def health_check():
    """Verify connectivity to SQLite, Redis, and Qdrant."""
    services: dict[str, str] = {}

    try:
        async with app.state.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        services["sqlite"] = "ok"
    except Exception as exc:
        services["sqlite"] = f"error: {exc}"

    try:
        pong = await app.state.redis.ping()
        services["redis"] = "ok" if pong else "error"
    except Exception as exc:
        services["redis"] = f"error: {exc}"

    try:
        await app.state.qdrant.get_collections()
        services["qdrant"] = "ok"
    except Exception as exc:
        services["qdrant"] = f"error: {exc}"

    overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"
    return {
        "status": overall,
        "version": settings.app_version,
        "groq_configured": bool(settings.groq_api_key and settings.groq_api_key != "your_groq_api_key_here"),
        "services": services,
    }
