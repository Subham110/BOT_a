import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core.config import Settings
from app.main import app


class _DummyConn:
    async def execute(self, *_args, **_kwargs):
        return None


class _DummyEngineCtx:
    async def __aenter__(self):
        return _DummyConn()

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _DummyEngine:
    def connect(self):
        return _DummyEngineCtx()


@pytest.mark.asyncio
async def test_api_prefix_middleware_routes_both_root_and_api_paths():
    prev_state = (
        getattr(app.state, "engine", None),
        getattr(app.state, "redis", None),
        getattr(app.state, "qdrant", None),
    )
    app.state.engine = _DummyEngine()
    app.state.redis = SimpleNamespace(ping=AsyncMock(return_value=True))
    app.state.qdrant = SimpleNamespace(get_collections=AsyncMock(return_value=[]))

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            direct = await client.get("/health")
            proxied = await client.get("/api/health")
    finally:
        app.state.engine, app.state.redis, app.state.qdrant = prev_state

    assert direct.status_code == 200
    assert proxied.status_code == 200
    assert direct.json()["services"] == {"sqlite": "ok", "redis": "ok", "qdrant": "ok"}
    assert proxied.json()["services"] == {"sqlite": "ok", "redis": "ok", "qdrant": "ok"}


def test_vercel_serverless_settings_defaults(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("VERCEL_URL", "bot-a-preview.vercel.app")
    cfg = Settings(qdrant_api_key="qdrant-secret")

    assert cfg.upload_dir == "/tmp/uploads"
    assert cfg.database_url == "sqlite+aiosqlite:////tmp/data/app.db"
    assert cfg.qdrant_api_key == "qdrant-secret"
    assert "https://bot-a-preview.vercel.app" in cfg.cors_origin_list


def test_root_vercel_json_multi_service_layout():
    root = Path(__file__).resolve().parents[2]
    data = json.loads((root / "vercel.json").read_text(encoding="utf-8"))

    assert data["services"]["backend"] == {
        "root": "backend",
        "framework": "fastapi",
        "entrypoint": "app/main.py",
    }
    assert data["services"]["frontend"] == {
        "root": "frontend",
        "framework": "vite",
    }
    assert data["rewrites"][0] == {
        "source": "/api/(.*)",
        "destination": {"service": "backend"},
    }
    assert data["rewrites"][-1] == {
        "source": "/(.*)",
        "destination": {"service": "frontend"},
    }
