import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeCancelledError

from app.agents.fast_rag_graph import THINK_SUGGESTION, build_fast_rag_graph
from app.agents.multi_agent_graph import get_graph_for_mode
from app.agents.supervisor import RoutingDecision
from app.schemas.chat import ChatCreate, ChatUpdate
from app.schemas.rag import RagSearchResponse, RetrievedChunk
from app.schemas.stream import ChatStreamRequest


class _DummyRedis:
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
        return 1

    async def exists(self, *keys: str) -> int:
        return sum(1 for k in keys if k in self._kv)

    async def mget(self, keys: list[str]):
        return [self._kv.get(k) for k in keys]

    async def hset(self, key: str, mapping: dict[str, str] | None = None, **kwargs):
        bucket = self._hashes.setdefault(key, {})
        if mapping:
            bucket.update(mapping)
        bucket.update(kwargs)
        return 1

    async def hget(self, key: str, field: str):
        return self._hashes.get(key, {}).get(field)

    async def hmget(self, key: str, fields: list[str]):
        bucket = self._hashes.get(key, {})
        return [bucket.get(f) for f in fields]

    async def zadd(self, *args, **kwargs):
        return 1

    async def zrevrange(self, *args, **kwargs):
        return []

    async def sadd(self, *args, **kwargs):
        return 1

    async def smembers(self, *args, **kwargs):
        return set()

    async def expire(self, *args, **kwargs):
        return True

    async def scan(self, *args, **kwargs):
        return 0, []


def test_stream_and_chat_schemas_support_think_mode_and_file_ids():
    req = ChatStreamRequest(message="Analyze contract", file_ids=["f1", "f2"], mode="research")
    assert req.mode == "research"
    assert req.resolved_file_ids == ["f1", "f2"]

    c_create = ChatCreate(title="Legal Review", think_mode=True)
    assert c_create.think_mode is True
    c_upd = ChatUpdate(think_mode=False)
    assert c_upd.think_mode is False


def test_mode_router_dispatches_fast_vs_research():
    redis = _DummyRedis()
    qdrant = MagicMock()

    with patch("app.agents.deep_research_graph.build_deep_research_graph", side_effect=["RAG_DEEP", "WEB_DEEP"]) as mock_build:
        assert get_graph_for_mode("fast", qdrant, redis) == "RAG_DEEP"
        assert mock_build.call_args.kwargs["enable_web_search"] is False

        assert get_graph_for_mode("research", qdrant, redis) == "WEB_DEEP"
        assert mock_build.call_args.kwargs["enable_web_search"] is True


async def test_fast_rag_uses_semantic_kb_and_never_calls_web_search():
    redis = _DummyRedis()
    qdrant = MagicMock()
    with patch("app.agents.fast_rag_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_fast_rag_graph(qdrant=qdrant, redis=redis)

    high_chunk = RetrievedChunk(
        chunk_id="c1",
        file_id="f1",
        file_name="nda_agreement.pdf",
        domain="legal",
        page_or_sheet="Page 2",
        chunk_index=0,
        text="Section 4 caps indemnification liability at USD 500,000.",
        score=0.84,
        rerank_score=2.1,
    )
    rag_resp = RagSearchResponse(
        query="What is the NDA indemnity cap?",
        project_id="p1",
        confidence="high",
        confidence_score=0.89,
        search_mode="semantic",
        chunks=[high_chunk],
    )
    decision = RoutingDecision(
        primary_route="legal",
        specialists=["legal"],
        needs_web_search=True,  # even if classifier asks for web, fast mode must block it
        requires_kb_or_web=True,
    )

    with (
        patch("app.agents.fast_rag_graph.search_memories", new=AsyncMock(return_value=[])),
        patch("app.agents.fast_rag_graph.classify_request", new=AsyncMock(return_value=decision)),
        patch("app.tools.kb_tools.retrieve_project_chunks", new=AsyncMock(return_value=rag_resp)) as kb_mock,
        patch("app.tools.web_search.run_web_search", new=AsyncMock()) as web_mock,
        patch(
            "app.agents.specialists.ainvoke_json_fallback",
            new=AsyncMock(
                return_value=AIMessage(
                    content='{"blocks":[{"type":"summary","text":"The indemnity cap is USD 500,000 per Section 4."}]}'
                )
            ),
        ),
        patch("app.agents.critic.get_groq_llm", side_effect=RuntimeError("skip fast critic llm")),
        patch("app.agents.suggestion.get_groq_llm", side_effect=RuntimeError("skip suggest llm")),
        patch("app.memory.manager.MemoryManager.extract_candidates", new=AsyncMock(return_value=[])),
    ):
        queue: asyncio.Queue = asyncio.Queue()
        res = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="What is the NDA indemnity cap?")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-fast-1",
                "domain": "legal",
                "has_attachments": True,
                "has_project_files": True,
                "confirm_memory_writes": False,
            },
            config={"configurable": {"thread_id": "t-fast-1", "event_queue": queue}},
        )

    web_mock.assert_not_called()
    kb_mock.assert_awaited_once()
    assert kb_mock.call_args.kwargs["search_mode"] == "semantic"
    assert res["evidence"]["kb_chunks"][0]["file_name"] == "nda_agreement.pdf"
    assert any(b.get("type") == "summary" and "500,000" in b["text"] for b in res["blocks"])
    assert not any(b.get("type") == "citations" for b in res["blocks"])


async def test_fast_rag_below_threshold_shows_think_chip_and_no_web_escalation():
    redis = _DummyRedis()
    qdrant = MagicMock()
    with patch("app.agents.fast_rag_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_fast_rag_graph(qdrant=qdrant, redis=redis)

    empty_rag = RagSearchResponse(
        query="Latest 2026 central bank repo rate?",
        project_id="p1",
        confidence="low",
        confidence_score=0.12,
        search_mode="semantic",
        chunks=[],
    )
    decision = RoutingDecision(
        primary_route="banking",
        specialists=["banking"],
        needs_web_search=True,
        requires_kb_or_web=True,
    )

    with (
        patch("app.agents.fast_rag_graph.search_memories", new=AsyncMock(return_value=[])),
        patch("app.agents.fast_rag_graph.classify_request", new=AsyncMock(return_value=decision)),
        patch("app.tools.kb_tools.retrieve_project_chunks", new=AsyncMock(return_value=empty_rag)),
        patch("app.tools.web_search.run_web_search", new=AsyncMock()) as web_mock,
    ):
        res = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Latest 2026 central bank repo rate?")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-fast-2",
                "domain": "banking",
                "has_attachments": False,
                "has_project_files": False,
                "confirm_memory_writes": False,
            },
            config={"configurable": {"thread_id": "t-fast-2"}},
        )

    web_mock.assert_not_called()
    assert res["insufficient_kb"] is True
    sugg_blocks = [b for b in res["blocks"] if b.get("type") == "suggestions"]
    assert sugg_blocks and THINK_SUGGESTION in sugg_blocks[0]["items"]


async def test_fast_rag_stop_cancels_execution():
    redis = _DummyRedis()
    qdrant = MagicMock()
    with patch("app.agents.fast_rag_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_fast_rag_graph(qdrant=qdrant, redis=redis)
    cancel_event = asyncio.Event()
    cancel_event.set()

    with pytest.raises((asyncio.CancelledError, NodeCancelledError)):
        await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Cancel me")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-fast-cancel",
                "domain": "general",
                "has_attachments": False,
                "has_project_files": False,
                "confirm_memory_writes": False,
            },
            config={"configurable": {"thread_id": "t-fast-cancel", "cancel_event": cancel_event}},
        )


async def test_think_off_deep_agent_reads_attached_files_with_zero_web_calls():
    from app.agents.deep_research_graph import build_deep_research_graph

    redis = _DummyRedis()
    qdrant = MagicMock()
    with patch("app.agents.deep_research_graph.AsyncPlainRedisSaver", side_effect=lambda *a, **kw: InMemorySaver()):
        graph = build_deep_research_graph(qdrant=qdrant, redis=redis, enable_web_search=False)

    low_semantic = RagSearchResponse(
        query="give me main point",
        project_id="p1",
        confidence="low",
        confidence_score=0.22,
        search_mode="semantic",
        chunks=[],
    )
    sampled = [
        RetrievedChunk(
            chunk_id="c1",
            file_id="f1",
            file_name="Ms. Madhu Suggestion.pdf",
            domain="general",
            page_or_sheet="Page 1",
            chunk_index=0,
            text="Improve weekly team standups and share clear sprint goals.",
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="c2",
            file_id="f2",
            file_name="Mr. Prasant.pdf",
            domain="general",
            page_or_sheet="Page 1",
            chunk_index=0,
            text="Automate QA smoke checks before release.",
            score=0.9,
        ),
    ]
    plan_json = '{"todos": [{"id": "1", "specialist": "general", "question": "Summarize main points from attached PDFs"}]}'
    reflect_json = '{"sufficient": true, "follow_up_question": "", "specialist": "general"}'
    synth_json = (
        '{"blocks": ['
        '{"type": "summary", "text": "Here are the unique points from your attached files."},'
        '{"type": "bullets", "title": null, "items": ["**Ms. Madhu Suggestion.pdf:** Clear sprint goals.", "**Mr. Prasant.pdf:** Automate QA checks."]}'
        "]}"
    )

    async def _mock_json_llm(messages, **kwargs):
        sys_txt = messages[0].content
        if "Deep Agent Planner" in sys_txt:
            return AIMessage(content=plan_json)
        if "Evaluate whether the gathered research notes" in sys_txt:
            return AIMessage(content=reflect_json)
        return AIMessage(content=synth_json)

    with (
        patch("app.agents.deep_research_graph.search_memories", new=AsyncMock(return_value=[])),
        patch("app.agents.deep_research_graph.classify_request", new=AsyncMock(return_value=RoutingDecision(primary_route="general", specialists=["general"], requires_kb_or_web=True))),
        patch("app.agents.deep_research_graph.ainvoke_json_fallback", side_effect=_mock_json_llm),
        patch("app.agents.deep_research_graph.get_groq_llm", return_value=MagicMock(ainvoke=AsyncMock(return_value=AIMessage(content="- Summarized note.")))),
        patch("app.tools.kb_tools.retrieve_project_chunks", new=AsyncMock(return_value=low_semantic)),
        patch("app.tools.kb_tools.fetch_file_excerpts", new=AsyncMock(return_value=sampled)) as sample_mock,
        patch("app.tools.web_search.run_web_search", new=AsyncMock()) as web_mock,
        patch("app.agents.critic.get_groq_llm", side_effect=RuntimeError("deterministic critic")),
        patch("app.agents.suggestion.get_groq_llm", side_effect=RuntimeError("fallback suggest")),
        patch("app.memory.manager.MemoryManager.extract_candidates", new=AsyncMock(return_value=[])),
    ):
        res = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="give me the main point and exact details file")],
                "user_id": "default",
                "project_id": "p1",
                "chat_id": "chat-rag-deep",
                "domain": "general",
                "file_ids": ["f1", "f2"],
                "has_attachments": True,
                "confirm_memory_writes": False,
            },
            config={"configurable": {"thread_id": "t-rag-deep"}},
        )

    web_mock.assert_not_called()
    assert sample_mock.await_count >= 1
    assert len(res["sources"]) == 2
    assert any(b.get("type") == "bullets" for b in res["blocks"])
    assert not any(b.get("type") in {"citations", "suggestions"} for b in res["blocks"])


def test_prompts_include_friendly_companion_and_missing_info_rules():
    from app.agents.prompts import (
        ASSISTANT_BEHAVIOR_RULES,
        FRIENDLY_COMPANION_RULES,
        SIMPLE_LANGUAGE_RULES,
        build_missing_info_fallback_blocks,
    )

    assert SIMPLE_LANGUAGE_RULES in ASSISTANT_BEHAVIOR_RULES
    assert FRIENDLY_COMPANION_RULES in ASSISTANT_BEHAVIOR_RULES
    assert "friend" in FRIENDLY_COMPANION_RULES.lower()
    assert "provide" in FRIENDLY_COMPANION_RULES.lower()
    assert "what they need to do" in FRIENDLY_COMPANION_RULES.lower()

    blocks = build_missing_info_fallback_blocks(reason_detail="No matching parts found")
    assert blocks[0]["type"] == "summary"
    assert "share a little more information" in blocks[0]["text"].lower()
    assert blocks[1]["type"] == "bullets"
    assert any("how you can help me answer" in item.lower() for item in blocks[1]["items"])
    assert blocks[2] == {"type": "suggestions", "items": [THINK_SUGGESTION]}
