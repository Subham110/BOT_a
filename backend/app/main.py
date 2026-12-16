import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import text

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
    settings = get_settings()
    setup_logging(settings.log_level)

    Path("./data").mkdir(parents=True, exist_ok=True)
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

    app.state.engine = get_engine()
    await init_db()

    app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
    app.state.qdrant = AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False)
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
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
