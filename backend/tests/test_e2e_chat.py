import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fpdf import FPDF
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing import TypedDict

import app.core.database as db_mod
from app.main import app


class _FakeRedis:
    def __init__(self) -> None:
        self._kv: dict[str, str] = {}

    async def ping(self) -> bool:
        return True

    async def get(self, key: str):
        return self._kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._kv[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        cnt = 0
        for k in keys:
            if k in self._kv:
                del self._kv[k]
                cnt += 1
        return cnt

    async def exists(self, *keys: str) -> int:
        return sum(1 for k in keys if k in self._kv)

    async def incr(self, key: str) -> int:
        val = int(self._kv.get(key, "0")) + 1
        self._kv[key] = str(val)
        return val

    async def expire(self, key: str, ttl: int) -> bool:
        return True

    async def scan(self, cursor: int = 0, match: str = "*", count: int = 100):
        return 0, []

    async def aclose(self) -> None:
        return None


def _build_test_hitl_graph():
    class S(TypedDict, total=False):
        messages: list
        user_id: str
        project_id: str
        chat_id: str
        domain: str
        has_attachments: bool
        confirm_memory_writes: bool

    saver = InMemorySaver()

    async def node_a(state: S, config):
        q = config["configurable"]["event_queue"]
        await q.put({"event": "agent_event", "data": {"step": "retrieve", "message": "Reading test.pdf..."}})
        decision = interrupt(
            {
                "category": "high_stakes_recommendation",
                "reason": "Review recommendation before delivery",
                "reasoning": "Test HITL checkpoint",
                "proposed_action": "Send summary",
                "editable_content": "Cap is USD 500,000.",
                "sources": ["test.pdf (Page 1)"],
            }
        )
        await q.put({"event": "token", "data": {"text": "Cap is USD 500,000."}})
        await q.put({"event": "block", "data": {"type": "summary", "text": "Cap is USD 500,000."}})
        return {"messages": state.get("messages", [])}

    g = StateGraph(S)
    g.add_node("a", node_a)
    g.add_edge(START, "a")
    g.add_edge("a", END)
    return g.compile(checkpointer=saver)


@pytest.mark.asyncio
async def test_end_to_end_project_upload_stream_hitl_resume(tmp_path: Path, monkeypatch):
    # Isolate SQLite & uploads into tmp_path
    db_file = tmp_path / "e2e.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    from app.core.config import get_settings

    get_settings.cache_clear()
    db_mod._engine = None
    db_mod._session_factory = None
    await db_mod.init_db()

    fake_redis = _FakeRedis()
    fake_qdrant = MagicMock()
    fake_qdrant.collection_exists = AsyncMock(return_value=True)
    fake_qdrant.get_collections = AsyncMock(return_value=[])
    fake_qdrant.delete = AsyncMock()
    fake_qdrant.close = AsyncMock()

    app.state.engine = db_mod.get_engine()
    app.state.redis = fake_redis
    app.state.qdrant = fake_qdrant
    app.state.active_streams = {}

    test_graph = _build_test_hitl_graph()

    with (
        patch("app.api.files.process_file_ingestion", new=AsyncMock()),
        patch("app.api.stream.get_graph_for_mode", return_value=test_graph),
        patch("app.api.stream.generate_chat_title", new=AsyncMock(return_value="NDA Cap Review")),
    ):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Create Project & Chat
            proj = (await client.post("/projects", json={"name": "E2E Legal", "domain": "legal"})).json()
            pid = proj["id"]
            chat = (await client.post(f"/projects/{pid}/chats", json={"title": "New Chat"})).json()
            cid = chat["id"]

            # 2. Upload PDF
            pdf = FPDF()
            pdf.set_font("Helvetica", size=11)
            pdf.add_page()
            pdf.multi_cell(0, 6, "Indemnity cap is USD 500,000.")
            pdf_bytes = bytes(pdf.output())

            up = await client.post(
                f"/projects/{pid}/files",
                files={"file": ("test.pdf", pdf_bytes, "application/pdf")},
                data={"domain": "legal"},
            )
            assert up.status_code == 202
            fid = up.json()["id"]
            st = await client.get(f"/files/{fid}/status")
            assert st.status_code == 200

            # 3. Stream chat -> hits HITL interrupt
            events1 = []
            async with client.stream(
                "POST", f"/chats/{cid}/stream", json={"message": "Recommend whether to sign.", "attachment_ids": [fid]}
            ) as resp:
                assert resp.status_code == 200
                ev = None
                async for line in resp.aiter_lines():
                    if line.startswith("event: "):
                        ev = line[7:]
                    elif line.startswith("data: "):
                        events1.append((ev, json.loads(line[6:])))

            assert any(e[0] == "interrupt" for e in events1)
            assert any(e[0] == "done" and e[1]["status"] == "interrupted" for e in events1)

            # 4. Resume HITL -> completes stream, updates title, persists messages
            events2 = []
            async with client.stream("POST", f"/chats/{cid}/resume", json={"action": "approve"}) as rresp:
                assert rresp.status_code == 200
                ev = None
                async for line in rresp.aiter_lines():
                    if line.startswith("event: "):
                        ev = line[7:]
                    elif line.startswith("data: "):
                        events2.append((ev, json.loads(line[6:])))

            assert any(e[0] == "block" and e[1]["type"] == "summary" for e in events2)
            assert any(e[0] == "title_updated" and e[1]["title"] == "NDA Cap Review" for e in events2)
            assert any(e[0] == "done" and e[1]["status"] == "complete" for e in events2)

            msgs = (await client.get(f"/chats/{cid}/messages")).json()
            assert len(msgs) == 2
            assert msgs[1]["role"] == "assistant"
            assert "500,000" in msgs[1]["content"]

            del_res = await client.delete(f"/projects/{pid}")
            assert del_res.status_code == 204

    await db_mod.get_engine().dispose()
    db_mod._engine = None
    db_mod._session_factory = None
    get_settings.cache_clear()
