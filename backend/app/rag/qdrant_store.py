import logging
from uuid import uuid4

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.core.config import get_settings
from app.ingestion.chunker import DocumentChunk

logger = logging.getLogger(__name__)

DENSE_VECTOR_SIZE = 384  # BAAI/bge-small-en-v1.5


async def ensure_knowledge_collection(qdrant: AsyncQdrantClient) -> str:
    settings = get_settings()
    collection = settings.qdrant_knowledge_collection
    exists = await qdrant.collection_exists(collection)
    if not exists:
        await qdrant.create_collection(
            collection_name=collection,
            vectors_config={"dense": VectorParams(size=DENSE_VECTOR_SIZE, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
        )
        for field_name in ("user_id", "project_id", "file_id", "domain"):
            await qdrant.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        logger.info("Created Qdrant collection '%s'", collection)
    return collection


async def upsert_document_chunks(
    qdrant: AsyncQdrantClient,
    chunks: list[DocumentChunk],
    dense_vectors: list[list[float]],
    sparse_vectors: list[dict],
) -> int:
    if not chunks:
        return 0
    collection = await ensure_knowledge_collection(qdrant)

    points: list[PointStruct] = []
    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
        points.append(
            PointStruct(
                id=str(uuid4()),
                vector={
                    "dense": dense,
                    "sparse": SparseVector(indices=sparse["indices"], values=sparse["values"]),
                },
                payload={
                    "user_id": chunk.user_id,
                    "project_id": chunk.project_id,
                    "file_id": chunk.file_id,
                    "file_name": chunk.file_name,
                    "domain": chunk.domain,
                    "page_or_sheet": chunk.page_or_sheet,
                    "chunk_index": chunk.chunk_index,
                    "injection_flagged": chunk.injection_flagged,
                    "text": chunk.text,
                },
            )
        )

    batch_size = 64
    for start in range(0, len(points), batch_size):
        await qdrant.upsert(collection_name=collection, points=points[start : start + batch_size])
    return len(points)


async def delete_file_vectors(qdrant: AsyncQdrantClient, user_id: str, project_id: str, file_id: str) -> None:
    settings = get_settings()
    collection = settings.qdrant_knowledge_collection
    if not await qdrant.collection_exists(collection):
        return
    await qdrant.delete(
        collection_name=collection,
        points_selector=Filter(
            must=[
                FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                FieldCondition(key="project_id", match=MatchValue(value=project_id)),
                FieldCondition(key="file_id", match=MatchValue(value=file_id)),
            ]
        ),
    )


async def delete_project_vectors(qdrant: AsyncQdrantClient, user_id: str, project_id: str) -> None:
    settings = get_settings()
    collection = settings.qdrant_knowledge_collection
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
