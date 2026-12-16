import asyncio
import logging
from threading import Lock

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class LocalReranker:
    """Local FastEmbed cross-encoder reranker with graceful RRF fallback."""

    def __init__(self) -> None:
        self._model: TextCrossEncoder | None = None
        self._failed = False
        self._lock = Lock()

    def _get_model(self) -> TextCrossEncoder | None:
        if self._failed:
            return None
        if self._model is None:
            with self._lock:
                if self._model is None and not self._failed:
                    settings = get_settings()
                    try:
                        logger.info("Loading local reranker model: %s", settings.reranker_model)
                        self._model = TextCrossEncoder(model_name=settings.reranker_model)
                    except Exception as exc:
                        logger.warning("Reranker unavailable, falling back to RRF scores: %s", exc)
                        self._failed = True
                        return None
        return self._model

    def _rerank_sync(self, query: str, documents: list[str]) -> list[float] | None:
        model = self._get_model()
        if model is None:
            return None
        return [float(s) for s in model.rerank(query, documents)]

    async def score(self, query: str, documents: list[str]) -> list[float] | None:
        if not documents:
            return []
        try:
            return await asyncio.to_thread(self._rerank_sync, query, documents)
        except Exception as exc:
            logger.warning("Reranking failed, falling back to RRF scores: %s", exc)
            return None


_reranker: LocalReranker | None = None


def get_reranker() -> LocalReranker:
    global _reranker
    if _reranker is None:
        _reranker = LocalReranker()
    return _reranker
