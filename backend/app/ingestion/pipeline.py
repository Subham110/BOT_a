import asyncio
import json
import logging
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import select

from app.core.config import get_settings
from app.core.database import IngestedFile, get_session_factory, utc_now
from app.core.redis_client import RedisCache
from app.ingestion.chunker import build_chunks
from app.ingestion.parsers import parse_file
from app.rag.embeddings import get_embedding_service
from app.rag.qdrant_store import delete_file_vectors, upsert_document_chunks

logger = logging.getLogger(__name__)


def _progress_key(file_id: str) -> str:
    return f"file_progress:{file_id}"


async def set_file_progress(redis: Redis, file_id: str, progress: int, stage: str) -> None:
    try:
        clamped = max(0, min(100, int(progress)))
        await redis.set(
            _progress_key(file_id),
            json.dumps({"progress": clamped, "stage": stage}),
            ex=3600,
        )
    except Exception as exc:
        logger.debug("Skipping progress update for %s: %s", file_id, exc)


async def get_file_progress(redis: Redis, file_id: str, fallback_status: str) -> tuple[int, str]:
    if fallback_status == "ready":
        return 100, "ready"
    if fallback_status == "failed":
        return 0, "failed"
    try:
        raw = await redis.get(_progress_key(file_id))
        if raw:
            data = json.loads(raw)
            return int(data.get("progress", 0)), str(data.get("stage", fallback_status))
    except Exception:
        pass
    return (5 if fallback_status == "processing" else 0), fallback_status


async def _ingest_inner(
    record: IngestedFile, qdrant: AsyncQdrantClient, redis: Redis, cache: RedisCache
) -> tuple[int, bool]:
    await set_file_progress(redis, record.id, 5, "parsing")
    segments = await parse_file(Path(record.storage_path), record.file_ext)
    await set_file_progress(redis, record.id, 18, "chunking")

    chunks, any_injection = await asyncio.to_thread(
        build_chunks,
        segments,
        user_id=record.user_id,
        project_id=record.project_id,
        file_id=record.id,
        file_name=record.file_name,
        domain=record.domain,
    )
    if not chunks:
        raise ValueError("No readable text content could be extracted from this file.")

    await set_file_progress(redis, record.id, 25, "embedding")

    async def _on_embed_progress(phase: str, done_batches: int, total_batches: int) -> None:
        ratio = done_batches / max(1, total_batches)
        if phase == "dense":
            pct = 25 + int(ratio * 57)  # 25% -> 82%
        else:
            pct = 82 + int(ratio * 8)  # 82% -> 90%
        await set_file_progress(redis, record.id, pct, "embedding")

    emb_service = get_embedding_service()
    dense_vecs, sparse_vecs = await emb_service.embed_texts(
        [c.text for c in chunks], cache=cache, on_progress=_on_embed_progress
    )

    await set_file_progress(redis, record.id, 92, "indexing")
    await delete_file_vectors(qdrant, record.user_id, record.project_id, record.id)
    await upsert_document_chunks(qdrant, chunks, dense_vecs, sparse_vecs)
    await cache.invalidate_prefix(f"rag:{record.user_id}:{record.project_id}:")
    await set_file_progress(redis, record.id, 98, "indexing")
    return len(chunks), any_injection


async def process_file_ingestion(file_id: str, qdrant: AsyncQdrantClient, redis: Redis) -> None:
    """Background ingestion: parse -> clean -> chunk -> embed -> upsert Qdrant with progress & timeout."""
    settings = get_settings()
    session_factory = get_session_factory()
    cache = RedisCache(redis)

    async with session_factory() as db:
        result = await db.execute(select(IngestedFile).where(IngestedFile.id == file_id))
        record = result.scalar_one_or_none()
        if record is None:
            return

        record.status = "processing"
        record.error_message = None
        record.updated_at = utc_now()
        await db.commit()
        await set_file_progress(redis, file_id, 2, "parsing")

        try:
            chunk_count, any_injection = await asyncio.wait_for(
                _ingest_inner(record, qdrant, redis, cache),
                timeout=float(settings.ingestion_timeout_seconds),
            )
            record.status = "ready"
            record.chunk_count = chunk_count
            record.injection_flagged = any_injection
            record.updated_at = utc_now()
            await db.commit()
            await set_file_progress(redis, file_id, 100, "ready")
            logger.info(
                "Ingested file '%s' (%d chunks, injection_flagged=%s)",
                record.file_name,
                chunk_count,
                any_injection,
            )
        except asyncio.TimeoutError:
            logger.error("Ingestion timed out after %ds for file_id=%s", settings.ingestion_timeout_seconds, file_id)
            record.status = "failed"
            record.error_message = f"Ingestion timed out after {settings.ingestion_timeout_seconds}s. Please retry or split very large files."
            record.updated_at = utc_now()
            await db.commit()
            await set_file_progress(redis, file_id, 0, "failed")
        except Exception as exc:
            logger.exception("Ingestion failed for file_id=%s", file_id)
            record.status = "failed"
            record.error_message = str(exc)[:1000]
            record.updated_at = utc_now()
            await db.commit()
            await set_file_progress(redis, file_id, 0, "failed")


async def recover_stale_ingestions(qdrant: AsyncQdrantClient, redis: Redis) -> None:
    """Re-queue any files left in queued/processing state after a server restart."""
    session_factory = get_session_factory()
    stale_ids: list[str] = []

    async with session_factory() as db:
        result = await db.execute(
            select(IngestedFile).where(IngestedFile.status.in_(["queued", "processing"]))
        )
        rows = list(result.scalars().all())
        for row in rows:
            if not Path(row.storage_path).exists():
                row.status = "failed"
                row.error_message = "Uploaded source file is missing on disk after restart."
                row.updated_at = utc_now()
                await set_file_progress(redis, row.id, 0, "failed")
            else:
                row.status = "queued"
                row.updated_at = utc_now()
                await set_file_progress(redis, row.id, 0, "queued")
                stale_ids.append(row.id)
        await db.commit()

    for fid in stale_ids:
        logger.info("Recovering interrupted file ingestion: file_id=%s", fid)
        await process_file_ingestion(fid, qdrant, redis)
