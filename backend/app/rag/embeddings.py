import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable
from threading import Lock
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding

from app.core.config import get_settings
from app.core.redis_client import RedisCache

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Thread-safe local FastEmbed dense + BM25 sparse embedding service with batch Redis cache."""

    def __init__(self) -> None:
        self._dense_model: TextEmbedding | None = None
        self._sparse_model: SparseTextEmbedding | None = None
        self._lock = Lock()

    def _get_dense(self) -> TextEmbedding:
        if self._dense_model is None:
            with self._lock:
                if self._dense_model is None:
                    settings = get_settings()
                    logger.info(
                        "Loading local dense embedding model: %s (threads=%d)",
                        settings.embedding_model,
                        settings.embedding_threads,
                    )
                    self._dense_model = TextEmbedding(
                        model_name=settings.embedding_model,
                        threads=settings.embedding_threads,
                    )
        return self._dense_model

    def _get_sparse(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            with self._lock:
                if self._sparse_model is None:
                    settings = get_settings()
                    logger.info(
                        "Loading local sparse BM25 model: %s (threads=%d)",
                        settings.sparse_embedding_model,
                        settings.embedding_threads,
                    )
                    self._sparse_model = SparseTextEmbedding(
                        model_name=settings.sparse_embedding_model,
                        threads=settings.embedding_threads,
                    )
        return self._sparse_model

    def _embed_dense_sync(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        model = self._get_dense()
        return [vec.tolist() for vec in model.embed(texts, batch_size=batch_size)]

    def _embed_sparse_sync(self, texts: list[str], batch_size: int = 16) -> list[dict[str, list[Any]]]:
        model = self._get_sparse()
        results: list[dict[str, list[Any]]] = []
        for sv in model.embed(texts, batch_size=batch_size):
            results.append({"indices": sv.indices.tolist(), "values": sv.values.tolist()})
        return results

    async def warmup(self) -> None:
        """Pre-load local embedding models without blocking the event loop."""
        try:
            await asyncio.to_thread(self._get_dense)
            await asyncio.to_thread(self._get_sparse)
            logger.info("Local embedding models warmed up")
        except Exception as exc:
            logger.warning("Embedding model warmup skipped: %s", exc)

    @staticmethod
    def _text_hash(prefix: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{prefix}:{digest}"

    async def embed_texts(
        self,
        texts: list[str],
        cache: RedisCache | None = None,
        on_progress: Callable[[str, int, int], Awaitable[None]] | None = None,
    ) -> tuple[list[list[float]], list[dict[str, list[Any]]]]:
        if not texts:
            return [], []

        settings = get_settings()
        batch_size = max(1, settings.embedding_batch_size)
        dense_out: list[list[float] | None] = [None] * len(texts)
        sparse_out: list[dict[str, list[Any]] | None] = [None] * len(texts)

        d_keys = [self._text_hash(f"emb:d:{settings.embedding_model}", txt) for txt in texts]
        s_keys = [self._text_hash(f"emb:s:{settings.sparse_embedding_model}", txt) for txt in texts]

        missing_dense_idx: list[int] = []
        missing_sparse_idx: list[int] = []

        if cache is not None:
            cached_d_list = await cache.mget_json(d_keys)
            cached_s_list = await cache.mget_json(s_keys)
            for i, (cached_d, cached_s) in enumerate(zip(cached_d_list, cached_s_list)):
                if isinstance(cached_d, list):
                    dense_out[i] = cached_d
                else:
                    missing_dense_idx.append(i)
                if isinstance(cached_s, dict) and "indices" in cached_s and "values" in cached_s:
                    sparse_out[i] = cached_s
                else:
                    missing_sparse_idx.append(i)
        else:
            missing_dense_idx = list(range(len(texts)))
            missing_sparse_idx = list(range(len(texts)))

        if missing_dense_idx:
            to_cache_dense: dict[str, Any] = {}
            total_dense_batches = (len(missing_dense_idx) + batch_size - 1) // batch_size
            for batch_num, start in enumerate(range(0, len(missing_dense_idx), batch_size), start=1):
                batch_indices = missing_dense_idx[start : start + batch_size]
                sub_texts = [texts[i] for i in batch_indices]
                computed_dense = await asyncio.to_thread(
                    self._embed_dense_sync, sub_texts, batch_size
                )
                for idx, vec in zip(batch_indices, computed_dense):
                    dense_out[idx] = vec
                    if cache is not None:
                        to_cache_dense[d_keys[idx]] = vec
                if on_progress is not None:
                    await on_progress("dense", batch_num, total_dense_batches)
            if cache is not None and to_cache_dense:
                await cache.mset_json(to_cache_dense, ttl_seconds=86400)
        elif on_progress is not None:
            await on_progress("dense", 1, 1)

        if missing_sparse_idx:
            to_cache_sparse: dict[str, Any] = {}
            total_sparse_batches = (len(missing_sparse_idx) + batch_size - 1) // batch_size
            for batch_num, start in enumerate(range(0, len(missing_sparse_idx), batch_size), start=1):
                batch_indices = missing_sparse_idx[start : start + batch_size]
                sub_texts = [texts[i] for i in batch_indices]
                computed_sparse = await asyncio.to_thread(
                    self._embed_sparse_sync, sub_texts, batch_size
                )
                for idx, svec in zip(batch_indices, computed_sparse):
                    sparse_out[idx] = svec
                    if cache is not None:
                        to_cache_sparse[s_keys[idx]] = svec
                if on_progress is not None:
                    await on_progress("sparse", batch_num, total_sparse_batches)
            if cache is not None and to_cache_sparse:
                await cache.mset_json(to_cache_sparse, ttl_seconds=86400)
        elif on_progress is not None:
            await on_progress("sparse", 1, 1)

        return [v for v in dense_out if v is not None], [v for v in sparse_out if v is not None]


_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
