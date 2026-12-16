import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeCancelledError
from langgraph.types import Command

from app.agents.deep_research_graph import build_deep_research_graph
from app.schemas.rag import RagSearchResponse, RetrievedChunk


class _ResearchFakeRedis:
    def __init__(self) -> None:
        self._kv: dict[str, str] = {}
        self._hashes: dict[str, dict[str, str]] = {}

    async def get(self, key: str):
        return self._kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self._kv[key] = value
        return True

    async def delete(self, *keys: str):
        for k in keys:
            self._kv.pop(k, None)
            self._hashes.pop(k, None)
        return 1

    async def exists(self, *keys: str) -> int:
        return sum(1 for k in keys if k in self._kv or k in self._hashes)

    async def hset(self, key: str, field: str | None = None, value: str | None = None, mapping: dict[str, str] | None = None):
        bucket = self._hashes.setdefault(key, {})
        if mapping:
            bucket.update(mapping)
        if field is not None and value is not None:
            bucket[field] = value
        return 1

    async def hgetall(self, key: str) -> dict[str, str]:
        return dict(self._hashes.get(key, {}))

    async def expire(self, *args, **kwargs):
        return True

    async def mget(self, keys: list[str]):
        return [self._kv.get(k) for k in keys]

    async def scan(self, *args, **kwargs):
        return 0, []


async def test_deep_research_end_to_end_with_mocked_web_search_and_scratchpad():
    redis = _ResearchFakeRedis()
    qdrant = MagicMock()

    with patch("app.agents.deep_research_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_deep_research_graph(qdrant=qdrant, redis=redis)

    kb_chunk = RetrievedChunk(
        chunk_id="c1",
        file_id="f1",
        file_name="solar_scheme.pdf",
        domain="finance",
        page_or_sheet="Page 1",
        chunk_index=0,
        text="Customers registered prior to scheme closure retain subsidy eligibility.",
        score=0.81,
        rerank_score=2.0,
    )
    rag_resp = RagSearchResponse(
        query="subsidy eligibility",
        project_id="p1",
        confidence="high",
        confidence_score=0.88,
        search_mode="semantic",
        chunks=[kb_chunk],
    )
    web_resp = {
        "provider": "duckduckgo",
        "query": "solar subsidy rules",
        "results": [
            {
                "title": "National Solar Portal Guidelines",
                "url": "https://example.gov/solar-guidelines",
                "snippet": "Approved installations prior to cut-off receive priority disbursement.",
            }
        ],
        "cached": False,
    }
    page_resp = {
        "url": "https://example.gov/solar-guidelines",
        "title": "National Solar Portal Guidelines",
        "content": "Disbursement rules state registered and approved claims remain valid.",
    }

    plan_json = (
        '{"todos": ['
        '{"id": "1", "specialist": "finance", "question": "Check subsidy registration rules in KB"},'
        '{"id": "2", "specialist": "legal", "question": "Check public scheme cutoff guidelines"}'
        "]}"
    )
    reflect_json = '{"sufficient": true, "follow_up_question": "", "specialist": "general"}'
    synth_json = (
        '{"blocks": ['
        '{"type": "summary", "text": "Eligible customers retain subsidy coverage when registered before closure."},'
        '{"type": "bullets", "title": null, "items": ["**Registration before closure:** Retains eligibility."]},'
        '{"type": "summary", "text": "In short, complete registration early."}'
        "]}"
    )

    queue: asyncio.Queue = asyncio.Queue()

    async def _mock_json_llm(messages, **kwargs):
        sys_txt = messages[0].content
        if "Deep Research Planner" in sys_txt:
            return AIMessage(content=plan_json)
        if "Evaluate whether the gathered research notes" in sys_txt:
            return AIMessage(content=reflect_json)
        return AIMessage(content=synth_json)

    with (
        patch("app.agents.deep_research_graph.search_memories", new=AsyncMock(return_value=[])),
        patch("app.agents.deep_research_graph.ainvoke_json_fallback", side_effect=_mock_json_llm),
        patch("app.agents.deep_research_graph.get_groq_llm", return_value=MagicMock(ainvoke=AsyncMock(return_value=AIMessage(content="- Key finding verified.")))),
        patch("app.tools.kb_tools.retrieve_project_chunks", new=AsyncMock(return_value=rag_resp)),
        patch("app.tools.web_search.run_web_search", new=AsyncMock(return_value=web_resp)) as web_mock,
        patch("app.tools.page_reader.read_web_page", new=AsyncMock(return_value=page_resp)),
        patch("app.agents.critic.get_groq_llm", side_effect=RuntimeError("deterministic critic")),
        patch("app.agents.suggestion.get_groq_llm", side_effect=RuntimeError("fallback suggest")),
        patch("app.memory.manager.MemoryManager.extract_candidates", new=AsyncMock(return_value=[])),
    ):
        res = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Compare subsidy eligibility before and after closure.")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-res-1",
                "domain": "finance",
                "has_attachments": False,
                "confirm_memory_writes": False,
            },
            config={"configurable": {"thread_id": "t-res-1", "event_queue": queue}},
        )

    assert web_mock.await_count >= 1
    assert res["scratchpad_key"] in redis._hashes
    assert "plan.md" in redis._hashes[res["scratchpad_key"]]
    assert any(k.startswith("notes_") for k in redis._hashes[res["scratchpad_key"]])

    events = []
    while not queue.empty():
        events.append(await queue.get())

    event_names = [e["event"] for e in events]
    assert "plan" in event_names
    assert "plan_update" in event_names
    assert "source_found" in event_names
    assert "report_section" in event_names


async def test_deep_research_hitl_sensitive_web_pause_and_resume():
    redis = _ResearchFakeRedis()
    qdrant = MagicMock()

    with patch("app.agents.deep_research_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_deep_research_graph(qdrant=qdrant, redis=redis)

    empty_rag = RagSearchResponse(
        query="confidential nda",
        project_id="p1",
        confidence="high",
        confidence_score=0.8,
        search_mode="semantic",
        chunks=[
            RetrievedChunk(
                chunk_id="c1",
                file_id="f1",
                file_name="nda.pdf",
                domain="legal",
                page_or_sheet="Page 1",
                chunk_index=0,
                text="Confidential NDA clauses.",
                score=0.8,
                rerank_score=1.8,
            )
        ],
    )
    plan_json = '{"todos": [{"id": "1", "specialist": "legal", "question": "Check confidential NDA terms"}]}'
    reflect_json = '{"sufficient": true, "follow_up_question": "", "specialist": "legal"}'
    synth_json = '{"blocks": [{"type": "summary", "text": "Verified NDA terms from uploaded contract."}]}'

    async def _mock_json_llm(messages, **kwargs):
        sys_txt = messages[0].content
        if "Deep Research Planner" in sys_txt:
            return AIMessage(content=plan_json)
        if "Evaluate whether the gathered research notes" in sys_txt:
            return AIMessage(content=reflect_json)
        return AIMessage(content=synth_json)

    cfg = {"configurable": {"thread_id": "t-res-hitl"}}
    with (
        patch("app.agents.deep_research_graph.search_memories", new=AsyncMock(return_value=[])),
        patch("app.agents.deep_research_graph.ainvoke_json_fallback", side_effect=_mock_json_llm),
        patch("app.agents.deep_research_graph.get_groq_llm", return_value=MagicMock(ainvoke=AsyncMock(return_value=AIMessage(content="- NDA note.")))),
        patch("app.tools.kb_tools.retrieve_project_chunks", new=AsyncMock(return_value=empty_rag)),
        patch("app.tools.web_search.run_web_search", new=AsyncMock(return_value={"results": []})) as web_mock,
        patch("app.agents.critic.get_groq_llm", side_effect=RuntimeError("deterministic critic")),
        patch("app.agents.suggestion.get_groq_llm", side_effect=RuntimeError("fallback suggest")),
        patch("app.memory.manager.MemoryManager.extract_candidates", new=AsyncMock(return_value=[])),
    ):
        paused = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Search confidential NDA terms")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-res-hitl",
                "domain": "legal",
                "has_attachments": False,
                "confirm_memory_writes": False,
            },
            config=cfg,
        )
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["category"] == "sensitive_web_search"
        web_mock.assert_not_called()

        resumed = await graph.ainvoke(Command(resume={"action": "reject"}), config=cfg)
        web_mock.assert_not_called()
        assert any(b.get("type") == "summary" for b in resumed["blocks"])


async def test_deep_research_stop_cancels_server_run():
    redis = _ResearchFakeRedis()
    qdrant = MagicMock()
    with patch("app.agents.deep_research_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_deep_research_graph(qdrant=qdrant, redis=redis)

    cancel_event = asyncio.Event()
    cancel_event.set()
    with pytest.raises((asyncio.CancelledError, NodeCancelledError)):
        await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Cancel research")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-res-cancel",
                "domain": "general",
                "has_attachments": False,
                "confirm_memory_writes": False,
            },
            config={"configurable": {"thread_id": "t-res-cancel", "cancel_event": cancel_event}},
        )


async def test_deep_research_filters_unrelated_low_score_kb_and_streams_cleanly_via_sse(tmp_path):
    import json
    import httpx
    import app.core.database as db_mod
    from app.core.config import get_settings
    from app.main import app

    db_file = tmp_path / "sse_research.db"
    monkeypatch_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    orig_db_url = get_settings().database_url
    get_settings.cache_clear()
    import os
    os.environ["DATABASE_URL"] = monkeypatch_url
    get_settings.cache_clear()

    db_mod._engine = None
    db_mod._session_factory = None
    await db_mod.init_db()

    fake_redis = _ResearchFakeRedis()
    fake_redis.incr = AsyncMock(return_value=1)
    fake_qdrant = MagicMock()
    fake_qdrant.collection_exists = AsyncMock(return_value=True)
    fake_qdrant.get_collections = AsyncMock(return_value=[])
    fake_qdrant.delete = AsyncMock()
    fake_qdrant.close = AsyncMock()

    app.state.engine = db_mod.get_engine()
    app.state.redis = fake_redis
    app.state.qdrant = fake_qdrant
    app.state.active_streams = {}

    unrelated_kb = RagSearchResponse(
        query="weather in bhubaneswar",
        project_id="p1",
        confidence="low",
        confidence_score=0.14,
        search_mode="semantic",
        chunks=[
            RetrievedChunk(
                chunk_id="u1",
                file_id="f_unrel",
                file_name="Mr. Bishnu Feedback.pdf",
                domain="general",
                page_or_sheet="Page 1",
                chunk_index=0,
                text="Office work feedback",
                score=0.14,
                rerank_score=-2.2,
            )
        ],
    )
    web_resp = {
        "provider": "duckduckgo",
        "query": "weather in bhubaneswar",
        "results": [
            {
                "title": "IMD Bhubaneswar Weather",
                "url": "https://example.org/weather",
                "snippet": "23C clear skies in Bhubaneswar.",
            }
        ],
        "cached": False,
    }
    plan_json = '{"todos": [{"id": "1", "specialist": "general", "question": "Check Bhubaneswar current weather"}]}'
    reflect_json = '{"sufficient": true, "follow_up_question": "", "specialist": "general"}'
    synth_json = '{"blocks": [{"type": "summary", "text": "Bhubaneswar is currently 23C with clear skies."}]}'

    async def _mock_json_llm(messages, **kwargs):
        sys_txt = messages[0].content
        if "Deep Agent Planner" in sys_txt:
            return AIMessage(content=plan_json)
        if "Evaluate whether the gathered research notes" in sys_txt:
            return AIMessage(content=reflect_json)
        return AIMessage(content=synth_json)

    try:
        with (
            patch("app.agents.deep_research_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()),
            patch("app.agents.deep_research_graph.search_memories", new=AsyncMock(return_value=[])),
            patch("app.agents.deep_research_graph.ainvoke_json_fallback", side_effect=_mock_json_llm),
            patch("app.agents.deep_research_graph.get_groq_llm", return_value=MagicMock(ainvoke=AsyncMock(return_value=AIMessage(content="- 23C clear.")))),
            patch("app.tools.kb_tools.retrieve_project_chunks", new=AsyncMock(return_value=unrelated_kb)),
            patch("app.tools.web_search.run_web_search", new=AsyncMock(return_value=web_resp)),
            patch("app.tools.page_reader.read_web_page", new=AsyncMock(return_value={"content": "23C clear"})),
            patch("app.agents.critic.get_groq_llm", side_effect=RuntimeError("deterministic critic")),
            patch("app.agents.suggestion.get_groq_llm", side_effect=RuntimeError("fallback suggest")),
            patch("app.memory.manager.MemoryManager.extract_candidates", new=AsyncMock(return_value=[])),
            patch("app.api.stream.generate_chat_title", new=AsyncMock(return_value="Bhubaneswar Weather")),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                p = (await client.post("/projects", json={"name": "Weather Test", "domain": "general"})).json()
                c = (await client.post(f"/projects/{p['id']}/chats", json={"title": "New Chat", "think_mode": True})).json()
                events = []
                async with client.stream(
                    "POST",
                    f"/chats/{c['id']}/stream",
                    json={"message": "weather details in bhubaneswar", "file_ids": [], "mode": "research"},
                ) as resp:
                    assert resp.status_code == 200
                    ev = ""
                    async for line in resp.aiter_lines():
                        if line.startswith("event: "):
                            ev = line[7:].strip()
                        elif line.startswith("data: "):
                            events.append((ev, json.loads(line[6:])))

                assert any(e[0] == "done" and e[1]["status"] == "complete" for e in events)
                source_titles = [e[1]["title"] for e in events if e[0] == "source_found"]
                assert "IMD Bhubaneswar Weather" in source_titles
                assert "Mr. Bishnu Feedback.pdf" not in source_titles
                msgs = (await client.get(f"/chats/{c['id']}/messages")).json()
                assert msgs[-1]["research_meta_json"] is not None
                await client.delete(f"/projects/{p['id']}")
    finally:
        await db_mod.get_engine().dispose()
        db_mod._engine = None
        db_mod._session_factory = None
        os.environ["DATABASE_URL"] = orig_db_url
        get_settings.cache_clear()


async def test_low_confidence_without_conflict_never_triggers_hitl_popup():
    from app.agents.hitl import check_low_confidence_or_conflict
    from app.schemas.response_blocks import ConfidenceBlock

    flagged, _ = check_low_confidence_or_conflict(
        confidence_level="low",
        conflicts_detected=False,
        has_kb_chunks=True,
        has_web_results=True,
    )
    assert flagged is False

    conflict_flagged, _ = check_low_confidence_or_conflict(
        confidence_level="low",
        conflicts_detected=True,
        has_kb_chunks=True,
        has_web_results=False,
    )
    assert conflict_flagged is True

    redis = _ResearchFakeRedis()
    qdrant = MagicMock()
    with patch("app.agents.deep_research_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_deep_research_graph(qdrant=qdrant, redis=redis, enable_web_search=False)

    low_rag = RagSearchResponse(
        query="daily meeting guide",
        project_id="p1",
        confidence="low",
        confidence_score=0.25,
        search_mode="semantic",
        chunks=[
            RetrievedChunk(
                chunk_id="c1",
                file_id="f1",
                file_name="notes.pdf",
                domain="general",
                page_or_sheet="Page 1",
                chunk_index=0,
                text="Weekly meeting notes.",
                score=0.25,
            )
        ],
    )
    plan_json = '{"todos": [{"id": "1", "specialist": "general", "question": "Summarize meeting structure"}]}'
    reflect_json = '{"sufficient": true, "follow_up_question": "", "specialist": "general"}'
    synth_json = '{"blocks": [{"type": "summary", "text": "Here is a simple guide to daily meetings."}]}'

    async def _mock_json_llm(messages, **kwargs):
        sys_txt = messages[0].content
        if "Deep Agent Planner" in sys_txt:
            return AIMessage(content=plan_json)
        if "Evaluate whether the gathered research notes" in sys_txt:
            return AIMessage(content=reflect_json)
        return AIMessage(content=synth_json)

    with (
        patch("app.agents.deep_research_graph.search_memories", new=AsyncMock(return_value=[])),
        patch("app.agents.deep_research_graph.classify_request", new=AsyncMock(return_value=MagicMock(requires_kb_or_web=True))),
        patch("app.agents.deep_research_graph.ainvoke_json_fallback", side_effect=_mock_json_llm),
        patch("app.agents.deep_research_graph.get_groq_llm", return_value=MagicMock(ainvoke=AsyncMock(return_value=AIMessage(content="- Weekly meeting.")))),
        patch("app.tools.kb_tools.retrieve_project_chunks", new=AsyncMock(return_value=low_rag)),
        patch("app.tools.kb_tools.fetch_file_excerpts", new=AsyncMock(return_value=low_rag.chunks)),
        patch(
            "app.agents.deep_research_graph.verify_groundedness",
            new=AsyncMock(return_value=(ConfidenceBlock(level="low", score=0.35), None, False)),
        ),
        patch("app.memory.manager.MemoryManager.extract_candidates", new=AsyncMock(return_value=[])),
    ):
        res = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="how can daily meetings be organized?")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-no-conf-hitl",
                "domain": "general",
                "file_ids": ["f1"],
                "has_attachments": True,
                "confirm_memory_writes": False,
            },
            config={"configurable": {"thread_id": "t-no-conf-hitl"}},
        )

    assert "__interrupt__" not in res
    assert not any(b.get("type") == "confidence" for b in res["blocks"])
    assert any(b.get("type") == "summary" for b in res["blocks"])
