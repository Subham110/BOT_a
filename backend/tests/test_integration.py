import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from redis.asyncio import Redis

import app.core.database as db_mod
from app.agents.checkpointer import AsyncPlainRedisSaver
from app.core.config import get_settings
from app.core.redis_client import RedisCache, enforce_rate_limit
from app.ingestion.chunker import DocumentChunk
from app.main import app, lifespan
from app.rag.qdrant_store import ensure_knowledge_collection, upsert_document_chunks

pytestmark = pytest.mark.integration


def _redis_url() -> str:
    return os.environ.get("REDIS_URL", "redis://localhost:6379/0")


def _qdrant_url() -> str:
    return os.environ.get("QDRANT_URL", "http://localhost:6333")


@pytest.mark.asyncio
async def test_integration_health_projects_chats_settings_and_qdrant_isolation(tmp_path: Path, monkeypatch):
    """Exercise real SQLite + real Redis + real Qdrant v1.13.4 through FastAPI lifespan and CRUD endpoints."""
    db_file = tmp_path / "integration.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("REDIS_URL", _redis_url())
    monkeypatch.setenv("QDRANT_URL", _qdrant_url())
    get_settings.cache_clear()
    db_mod._engine = None
    db_mod._session_factory = None

    fake_emb = MagicMock()
    fake_emb.warmup = AsyncMock()

    user_id = f"ci-user-{uuid4().hex[:8]}"
    created_project_id: str | None = None

    with (
        patch("app.main.get_embedding_service", return_value=fake_emb),
        patch("app.main.recover_stale_ingestions", new=AsyncMock()),
    ):
        async with lifespan(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://integration-test",
                headers={"X-User-Id": user_id},
            ) as client:
                # 1. Live /health reports all backing stores ok and bumped version
                health_res = await client.get("/health")
                assert health_res.status_code == 200
                health = health_res.json()
                assert health["status"] == "ok"
                assert health["version"] == get_settings().app_version
                assert health["services"] == {"sqlite": "ok", "redis": "ok", "qdrant": "ok"}

                # 2. Settings PATCH & GET persistence in SQLite
                patch_res = await client.patch("/settings", json={"bot_name": "CI_BOT", "theme": "dark"})
                assert patch_res.status_code == 200
                assert patch_res.json()["bot_name"] == "CI_BOT"
                assert patch_res.json()["theme"] == "dark"

                # 3. Project & Chat CRUD persistence
                proj_res = await client.post(
                    "/projects",
                    json={"name": "CI Integration Project", "domain": "legal", "description": "Live DB test"},
                )
                assert proj_res.status_code == 201
                created_project_id = proj_res.json()["id"]

                chat_res = await client.post(
                    f"/projects/{created_project_id}/chats",
                    json={"title": "CI Chat", "think_mode": True},
                )
                assert chat_res.status_code == 201
                chat_id = chat_res.json()["id"]

                chats_list = await client.get(f"/projects/{created_project_id}/chats")
                assert chats_list.status_code == 200
                assert any(c["id"] == chat_id and c["think_mode"] is True for c in chats_list.json())

                # 4. Real Qdrant collection creation, hybrid vector upsert, filtered query, and cascade delete
                qdrant: AsyncQdrantClient = app.state.qdrant
                collection = await ensure_knowledge_collection(qdrant)
                chunk = DocumentChunk(
                    user_id=user_id,
                    project_id=created_project_id,
                    file_id="ci-file-1",
                    file_name="ci_contract.pdf",
                    domain="legal",
                    page_or_sheet="Page 1",
                    chunk_index=0,
                    text="Indemnification liability shall not exceed USD 250,000.",
                    injection_flagged=False,
                )
                inserted = await upsert_document_chunks(
                    qdrant,
                    [chunk],
                    dense_vectors=[[0.1] * 384],
                    sparse_vectors=[{"indices": [1, 7], "values": [1.0, 0.5]}],
                )
                assert inserted == 1

                hits = await qdrant.query_points(
                    collection_name=collection,
                    query=[0.1] * 384,
                    using="dense",
                    query_filter=Filter(
                        must=[
                            FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                            FieldCondition(key="project_id", match=MatchValue(value=created_project_id)),
                        ]
                    ),
                    limit=5,
                    with_payload=True,
                )
                assert len(hits.points) == 1
                assert hits.points[0].payload["file_name"] == "ci_contract.pdf"

                # Deleting the project cascades to Qdrant vectors
                del_res = await client.delete(f"/projects/{created_project_id}")
                assert del_res.status_code == 204
                created_project_id = None

                after_del = await qdrant.query_points(
                    collection_name=collection,
                    query=[0.1] * 384,
                    using="dense",
                    query_filter=Filter(
                        must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
                    ),
                    limit=5,
                )
                assert len(after_del.points) == 0

    db_mod._engine = None
    db_mod._session_factory = None
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_integration_redis_cache_checkpointer_rate_limit_and_voice_cache(tmp_path: Path, monkeypatch):
    """Exercise real Redis 7.4 for RedisCache, scratchpad, LangGraph checkpointer, rate limiter, and voice cache."""
    db_file = tmp_path / "integration_redis.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("REDIS_URL", _redis_url())
    monkeypatch.setenv("QDRANT_URL", _qdrant_url())
    get_settings.cache_clear()
    db_mod._engine = None
    db_mod._session_factory = None

    redis = Redis.from_url(_redis_url(), decode_responses=True)
    run_id = uuid4().hex[:10]
    cache_key = f"ci:cache:{run_id}"
    scratch_key = f"ci:scratch:{run_id}"
    thread_id = f"ci-thread-{run_id}"
    rl_user = f"ci-rl-{run_id}"

    try:
        cache = RedisCache(redis)
        await cache.set_json(cache_key, {"ok": True, "n": 42}, ttl_seconds=60)
        assert await cache.get_json(cache_key) == {"ok": True, "n": 42}

        await cache.save_scratchpad_file(scratch_key, "notes.md", "CI scratchpad note", ttl_seconds=60)
        assert await cache.load_scratchpad(scratch_key) == {"notes.md": "CI scratchpad note"}

        # Rate limiter against real Redis INCR + EXPIRE
        fake_req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(redis=redis)), client=SimpleNamespace(host="127.0.0.1"))
        await enforce_rate_limit(fake_req, rl_user, limit=2, scope="ci_test")
        await enforce_rate_limit(fake_req, rl_user, limit=2, scope="ci_test")
        with pytest.raises(HTTPException) as exc_info:
            await enforce_rate_limit(fake_req, rl_user, limit=2, scope="ci_test")
        assert exc_info.value.status_code == 429

        # LangGraph AsyncPlainRedisSaver round-trip
        saver = AsyncPlainRedisSaver(redis=redis, ttl_seconds=120)
        cfg = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        cp = {
            "v": 1,
            "id": f"cp-{run_id}",
            "ts": "2026-12-17T00:00:00+00:00",
            "channel_values": {"topic": "ci-check"},
            "channel_versions": {"topic": "1"},
            "versions_seen": {},
        }
        saved_cfg = await saver.aput(cfg, cp, {"source": "input", "step": 1, "parents": {}}, {"topic": "1"})
        loaded = await saver.aget_tuple(saved_cfg)
        assert loaded is not None
        assert loaded.checkpoint["channel_values"]["topic"] == "ci-check"

        # /voice/transcribe caching against real Redis (only Groq STT mocked)
        fake_emb = MagicMock()
        fake_emb.warmup = AsyncMock()
        whisper_resp = SimpleNamespace(
            text="Integration test voice clip",
            language="english",
            duration=2.2,
            segments=[{"avg_logprob": -0.1, "no_speech_prob": 0.02}],
        )
        create_mock = AsyncMock(return_value=whisper_resp)
        fake_groq = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create_mock)))

        with (
            patch("app.main.get_embedding_service", return_value=fake_emb),
            patch("app.main.recover_stale_ingestions", new=AsyncMock()),
            patch("app.tools.voice_transcribe.ensure_groq_configured", return_value="gsk-ci-test"),
            patch("app.tools.voice_transcribe.AsyncGroq", return_value=fake_groq),
        ):
            async with lifespan(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://integration-test",
                    headers={"X-User-Id": f"ci-voice-{run_id}"},
                ) as client:
                    payload = {"audio": ("ci.webm", f"unique-ci-audio-{run_id}".encode(), "audio/webm")}
                    r1 = await client.post("/voice/transcribe", files=payload, data={"language_hint": "en"})
                    assert r1.status_code == 200
                    assert r1.json()["text"] == "Integration test voice clip"
                    assert create_mock.await_count == 1

                    r2 = await client.post("/voice/transcribe", files=payload, data={"language_hint": "en"})
                    assert r2.status_code == 200
                    assert r2.json() == r1.json()
                    assert create_mock.await_count == 1
    finally:
        keys = await redis.keys(f"*{run_id}*")
        if keys:
            await redis.delete(*keys)
        await redis.aclose()
        db_mod._engine = None
        db_mod._session_factory = None
        get_settings.cache_clear()
