import logging
import math
from typing import Literal

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, Fusion, FusionQuery, MatchAny, MatchValue, Prefetch, SparseVector

from app.core.redis_client import RedisCache, make_cache_key
from app.rag.embeddings import get_embedding_service
from app.rag.qdrant_store import ensure_knowledge_collection
from app.rag.reranker import get_reranker
from app.schemas.rag import RagSearchResponse, RetrievedChunk

logger = logging.getLogger(__name__)


def _compute_confidence(chunks: list[RetrievedChunk]) -> tuple[str, float]:
    if not chunks:
        return "low", 0.0
    top = chunks[0]
    if top.rerank_score is not None:
        # Logistic scaling maps ms-marco logit [-6, +6] smoothly onto (0, 1)
        norm = round(1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, top.rerank_score)))), 4)
        if top.rerank_score >= 1.0:
            return "high", max(norm, 0.75)
        if top.rerank_score >= -0.2:
            return "medium", norm
        return "low", norm
    score = round(max(0.0, min(1.0, float(top.score))), 4)
    if score >= 0.55:
        return "high", score
    if score >= 0.35:
        return "medium", score
    return "low", score


async def retrieve_project_chunks(
    *,
    qdrant: AsyncQdrantClient,
    cache: RedisCache | None,
    user_id: str,
    project_id: str,
    query: str,
    domain: str | None = None,
    top_k: int = 7,
    rerank_top_n: int | None = None,
    search_mode: Literal["semantic", "hybrid"] = "semantic",
    file_ids: list[str] | None = None,
) -> RagSearchResponse:
    final_limit = rerank_top_n if rerank_top_n is not None else top_k
    files_key = ",".join(sorted(file_ids)) if file_ids else "all"
    cache_key = make_cache_key(
        f"rag:{search_mode}:{user_id}:{project_id}",
        query,
        domain or "all",
        top_k,
        final_limit,
        files_key,
    )
    if cache is not None:
        cached = await cache.get_json(cache_key)
        if isinstance(cached, dict):
            resp = RagSearchResponse(**cached)
            resp.cached = True
            return resp

    collection = await ensure_knowledge_collection(qdrant)
    emb_service = get_embedding_service()
    dense_vecs, sparse_vecs = await emb_service.embed_texts([query], cache=cache)
    dense_q = dense_vecs[0]

    conditions = [
        FieldCondition(key="user_id", match=MatchValue(value=user_id)),
        FieldCondition(key="project_id", match=MatchValue(value=project_id)),
    ]
    if domain and domain != "general":
        conditions.append(FieldCondition(key="domain", match=MatchValue(value=domain)))
    if file_ids:
        conditions.append(FieldCondition(key="file_id", match=MatchAny(any=file_ids)))
    q_filter = Filter(must=conditions)

    if search_mode == "semantic":
        candidate_limit = max(top_k, 6)
        response = await qdrant.query_points(
            collection_name=collection,
            query=dense_q,
            using="dense",
            query_filter=q_filter,
            limit=candidate_limit,
            with_payload=True,
        )
    else:
        sparse_q = SparseVector(indices=sparse_vecs[0]["indices"], values=sparse_vecs[0]["values"])
        candidate_limit = max(top_k * 4, 20)
        response = await qdrant.query_points(
            collection_name=collection,
            prefetch=[
                Prefetch(query=dense_q, using="dense", filter=q_filter, limit=candidate_limit),
                Prefetch(query=sparse_q, using="sparse", filter=q_filter, limit=candidate_limit),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            query_filter=q_filter,
            limit=candidate_limit,
            with_payload=True,
        )

    candidates: list[RetrievedChunk] = []
    for pt in response.points:
        payload = pt.payload or {}
        candidates.append(
            RetrievedChunk(
                chunk_id=str(pt.id),
                file_id=str(payload.get("file_id", "")),
                file_name=str(payload.get("file_name", "unknown")),
                domain=str(payload.get("domain", "general")),
                page_or_sheet=str(payload.get("page_or_sheet", "")),
                chunk_index=int(payload.get("chunk_index", 0)),
                text=str(payload.get("text", "")),
                score=float(pt.score),
                injection_flagged=bool(payload.get("injection_flagged", False)),
            )
        )

    if candidates:
        reranker = get_reranker()
        rerank_scores = await reranker.score(query, [c.text for c in candidates])
        if rerank_scores is not None and len(rerank_scores) == len(candidates):
            for chunk, r_score in zip(candidates, rerank_scores):
                chunk.rerank_score = r_score
            candidates.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else c.score, reverse=True)

    final_chunks = candidates[:final_limit]
    conf_label, conf_score = _compute_confidence(final_chunks)
    result = RagSearchResponse(
        query=query,
        project_id=project_id,
        confidence=conf_label,
        confidence_score=conf_score,
        search_mode=search_mode,
        chunks=final_chunks,
        cached=False,
    )
    if cache is not None:
        await cache.set_json(cache_key, result.model_dump(), ttl_seconds=900)
    return result


async def fetch_file_excerpts(
    *,
    qdrant: AsyncQdrantClient,
    user_id: str,
    project_id: str,
    file_ids: list[str] | None = None,
    per_file_limit: int = 4,
    max_total: int = 24,
) -> list[RetrievedChunk]:
    """
    Directly sample ordered chunks from Qdrant for attached or project files so broad
    multi-file summarization and deduplication queries work even when query overlap is low.
    """
    collection = await ensure_knowledge_collection(qdrant)
    conditions = [
        FieldCondition(key="user_id", match=MatchValue(value=user_id)),
        FieldCondition(key="project_id", match=MatchValue(value=project_id)),
    ]
    if file_ids:
        conditions.append(FieldCondition(key="file_id", match=MatchAny(any=file_ids)))
    q_filter = Filter(must=conditions)

    points, _ = await qdrant.scroll(
        collection_name=collection,
        scroll_filter=q_filter,
        limit=120,
        with_payload=True,
        with_vectors=False,
    )

    by_file: dict[str, list[RetrievedChunk]] = {}
    for pt in points:
        payload = pt.payload or {}
        fid = str(payload.get("file_id", ""))
        chunk = RetrievedChunk(
            chunk_id=str(pt.id),
            file_id=fid,
            file_name=str(payload.get("file_name", "unknown")),
            domain=str(payload.get("domain", "general")),
            page_or_sheet=str(payload.get("page_or_sheet", "")),
            chunk_index=int(payload.get("chunk_index", 0)),
            text=str(payload.get("text", "")),
            score=0.9,
            injection_flagged=bool(payload.get("injection_flagged", False)),
        )
        by_file.setdefault(fid, []).append(chunk)

    selected: list[RetrievedChunk] = []
    for fid in by_file:
        ordered = sorted(by_file[fid], key=lambda c: c.chunk_index)
        selected.extend(ordered[:per_file_limit])
        if len(selected) >= max_total:
            break
    return selected[:max_total]
