import logging
from datetime import datetime, timezone
from uuid import uuid4

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.core.config import get_settings
from app.core.redis_client import RedisCache
from app.rag.embeddings import get_embedding_service
from app.schemas.memory import MemoryRecord, MemoryType

logger = logging.getLogger(__name__)
MEMORY_VECTOR_SIZE = 384


async def ensure_memory_collection(qdrant: AsyncQdrantClient) -> str:
    settings = get_settings()
    collection = settings.qdrant_memory_collection
    if not await qdrant.collection_exists(collection):
        await qdrant.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=MEMORY_VECTOR_SIZE, distance=Distance.COSINE),
        )
        for field_name in ("user_id", "project_id", "memory_type", "source_chat_id"):
            await qdrant.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        logger.info("Created Qdrant memory collection '%s'", collection)
    return collection


def _point_to_record(point_id: str, payload: dict, score: float | None = None) -> MemoryRecord:
    return MemoryRecord(
        id=str(point_id),
        user_id=str(payload.get("user_id", "default")),
        project_id=str(payload.get("project_id", "")),
        memory_type=payload.get("memory_type", "semantic"),
        content=str(payload.get("content", "")),
        confidence=float(payload.get("confidence", 0.8)),
        source_chat_id=str(payload.get("source_chat_id", "")),
        created_at=datetime.fromisoformat(payload["created_at"]),
        updated_at=datetime.fromisoformat(payload["updated_at"]),
        score=score,
    )


async def search_memories(
    *,
    qdrant: AsyncQdrantClient,
    cache: RedisCache | None,
    user_id: str,
    project_id: str,
    query: str,
    memory_type: MemoryType | None = None,
    top_k: int = 5,
) -> list[MemoryRecord]:
    collection = await ensure_memory_collection(qdrant)
    emb_service = get_embedding_service()
    dense_vecs, _ = await emb_service.embed_texts([query], cache=cache)

    conditions = [
        FieldCondition(key="user_id", match=MatchValue(value=user_id)),
        FieldCondition(key="project_id", match=MatchValue(value=project_id)),
    ]
    if memory_type:
        conditions.append(FieldCondition(key="memory_type", match=MatchValue(value=memory_type)))

    res = await qdrant.query_points(
        collection_name=collection,
        query=dense_vecs[0],
        query_filter=Filter(must=conditions),
        limit=top_k,
        with_payload=True,
    )
    return [_point_to_record(str(pt.id), pt.payload or {}, float(pt.score)) for pt in res.points]


async def list_memories(
    *,
    qdrant: AsyncQdrantClient,
    user_id: str,
    project_id: str | None = None,
    memory_type: MemoryType | None = None,
    limit: int = 100,
) -> list[MemoryRecord]:
    collection = await ensure_memory_collection(qdrant)
    conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    if project_id:
        conditions.append(FieldCondition(key="project_id", match=MatchValue(value=project_id)))
    if memory_type:
        conditions.append(FieldCondition(key="memory_type", match=MatchValue(value=memory_type)))

    points, _ = await qdrant.scroll(
        collection_name=collection,
        scroll_filter=Filter(must=conditions),
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    records = [_point_to_record(str(pt.id), pt.payload or {}) for pt in points]
    records.sort(key=lambda r: r.updated_at, reverse=True)
    return records


async def upsert_memory(
    *,
    qdrant: AsyncQdrantClient,
    cache: RedisCache | None,
    user_id: str,
    project_id: str,
    memory_type: MemoryType,
    content: str,
    confidence: float,
    source_chat_id: str = "",
    memory_id: str | None = None,
    created_at: datetime | None = None,
) -> MemoryRecord:
    collection = await ensure_memory_collection(qdrant)
    emb_service = get_embedding_service()
    dense_vecs, _ = await emb_service.embed_texts([content], cache=cache)

    now = datetime.now(timezone.utc)
    mid = memory_id or str(uuid4())
    created_iso = (created_at or now).isoformat()
    updated_iso = now.isoformat()

    payload = {
        "user_id": user_id,
        "project_id": project_id,
        "memory_type": memory_type,
        "content": content,
        "confidence": float(confidence),
        "source_chat_id": source_chat_id,
        "created_at": created_iso,
        "updated_at": updated_iso,
    }
    await qdrant.upsert(
        collection_name=collection,
        points=[PointStruct(id=mid, vector=dense_vecs[0], payload=payload)],
    )
    return _point_to_record(mid, payload)


async def get_memory_by_id(
    *, qdrant: AsyncQdrantClient, user_id: str, memory_id: str
) -> MemoryRecord | None:
    collection = await ensure_memory_collection(qdrant)
    points = await qdrant.retrieve(collection_name=collection, ids=[memory_id], with_payload=True)
    if not points:
        return None
    payload = points[0].payload or {}
    if payload.get("user_id") != user_id:
        return None
    return _point_to_record(str(points[0].id), payload)


async def delete_memory_by_id(
    *, qdrant: AsyncQdrantClient, user_id: str, memory_id: str
) -> bool:
    existing = await get_memory_by_id(qdrant=qdrant, user_id=user_id, memory_id=memory_id)
    if existing is None:
        return False
    collection = await ensure_memory_collection(qdrant)
    await qdrant.delete(collection_name=collection, points_selector=[memory_id])
    return True


async def delete_project_memories(
    *, qdrant: AsyncQdrantClient, user_id: str, project_id: str
) -> None:
    settings = get_settings()
    collection = settings.qdrant_memory_collection
    if not await qdrant.collection_exists(collection):
        return
    await qdrant.delete(
        collection_name=collection,
        points_selector=Filter(
            must=[
                FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                FieldCondition(key="project_id", match=MatchValue(value=project_id)),
            ]
        ),
    )
