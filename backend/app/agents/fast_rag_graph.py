import asyncio
import logging
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from app.agents.checkpointer import AsyncPlainRedisSaver
from app.agents.critic import verify_groundedness
from app.agents.guardrails import validate_user_input
from app.agents.harness import AgentHarness
from app.agents.prompts import THINK_SUGGESTION, build_missing_info_fallback_blocks
from app.agents.specialists import synthesize_specialist_blocks
from app.agents.suggestion import generate_suggestions
from app.agents.supervisor import RoutingDecision, classify_request
from app.core.config import get_settings
from app.core.redis_client import RedisCache
from app.memory.compactor import compact_conversation_if_needed
from app.memory.manager import MemoryManager
from app.memory.qdrant_memory import search_memories
from app.schemas.response_blocks import blocks_to_markdown
from app.tools.kb_tools import make_kb_search_tool
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class FastRagState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    project_id: str
    chat_id: str
    domain: str
    has_attachments: bool
    has_project_files: bool
    confirm_memory_writes: bool

    memories_context: str
    routing: dict[str, Any]
    evidence: dict[str, Any]
    blocks: list[dict[str, Any]]
    insufficient_kb: bool


def _latest_user_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def build_fast_rag_graph(qdrant: AsyncQdrantClient, redis: Redis):
    """
    Mode A (Think OFF): Fast Semantic RAG over Qdrant + local reranking + long-term memory.
    Never invokes web search or Deep Agent tools.
    """
    checkpointer = AsyncPlainRedisSaver(redis=redis)
    cache = RedisCache(redis)
    mem_manager = MemoryManager(qdrant=qdrant, cache=cache)

    def _make_harness(config: RunnableConfig) -> AgentHarness:
        cfg = config.get("configurable", {})
        return AgentHarness(
            event_queue=cfg.get("event_queue"),
            cancel_event=cfg.get("cancel_event"),
        )

    async def memory_read_node(state: FastRagState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        query = validate_user_input(_latest_user_text(state["messages"]))
        await harness.emit_activity("memory_read", "Retrieving relevant project memories...")

        memories = await search_memories(
            qdrant=qdrant,
            cache=cache,
            user_id=state["user_id"],
            project_id=state["project_id"],
            query=query,
            top_k=5,
        )
        mem_ctx = "\n".join(
            f"- [{m.memory_type}, conf={m.confidence:.2f}] {m.content}" for m in memories
        )
        return {"memories_context": mem_ctx}

    async def classify_node(state: FastRagState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        query = _latest_user_text(state["messages"])
        await harness.emit_activity("supervisor", "Classifying query for Fast Semantic RAG...")

        decision = await harness.run_with_retry(
            "fast_classify",
            lambda: classify_request(
                query=query,
                project_domain=state.get("domain", "general"),
                has_attachments=state.get("has_attachments", False),
            ),
            retries=1,
            timeout=20.0,
            payload_for_guard={"q": query[:100]},
        )
        # Enforce Fast Mode invariant: strip 'search' and 'deep' routes
        domain_specs: list[Literal["general", "legal", "banking", "finance", "search"]] = [
            s for s in decision.specialists if s in {"general", "legal", "banking", "finance"}
        ]
        if not domain_specs:
            proj_dom = state.get("domain", "general")
            fallback_spec = proj_dom if proj_dom in {"legal", "banking", "finance"} else "general"
            domain_specs = [fallback_spec]  # type: ignore[list-item]

        fast_decision = RoutingDecision(
            primary_route=domain_specs[0],
            specialists=domain_specs,
            needs_web_search=False,
            requires_kb_or_web=decision.requires_kb_or_web,
            is_complex_deep_task=False,
            needs_comparison=decision.needs_comparison,
            reasoning=decision.reasoning,
        )
        labels = ", ".join(s.capitalize() for s in fast_decision.specialists)
        await harness.emit_activity("route_selected", f"Fast Mode → {labels}")
        return {"routing": fast_decision.model_dump()}

    async def semantic_retrieve_node(state: FastRagState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        settings = get_settings()
        query = _latest_user_text(state["messages"])
        decision = RoutingDecision(**state["routing"])

        # Only register KB search tool — web tools are intentionally omitted
        registry = ToolRegistry()
        registry.register(
            make_kb_search_tool(
                qdrant=qdrant,
                cache=cache,
                user_id=state["user_id"],
                project_id=state["project_id"],
            )
        )

        # Use detected specialist domain if specific (legal/banking/finance), else project domain
        detected_domain = next(
            (s for s in decision.specialists if s in {"legal", "banking", "finance"}),
            state.get("domain", "general"),
        )
        filter_domain = detected_domain if detected_domain in {"legal", "banking", "finance"} else None

        await harness.emit_activity("kb_search", "Searching project knowledge base (semantic)...")
        kb_res = await harness.run_with_retry(
            "search_knowledge_base",
            lambda: registry.execute(
                "search_knowledge_base",
                {
                    "query": query,
                    "domain": filter_domain,
                    "top_k": settings.fast_top_k,
                    "rerank_top_n": settings.rerank_top_n,
                    "search_mode": "semantic",
                },
                domain=state.get("domain", "general"),
            ),
            payload_for_guard={"query": query[:100], "domain": filter_domain},
        )
        chunks = kb_res.get("chunks", [])
        if chunks:
            top_files = ", ".join(dict.fromkeys(c["file_name"] for c in chunks[:3]))
            await harness.emit_activity("kb_read", f"Reading {top_files}...")

        return {
            "evidence": {
                "kb_chunks": chunks,
                "kb_confidence": kb_res.get("confidence", "low"),
                "confidence_score": float(kb_res.get("confidence_score", 0.0)),
                "kb_context": kb_res.get("context", ""),
                "web_results": [],
                "web_pages": [],
            }
        }

    async def synthesize_fast_node(state: FastRagState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        settings = get_settings()
        query = _latest_user_text(state["messages"])
        decision = RoutingDecision(**state["routing"])
        evidence = state.get("evidence", {})
        chunks = evidence.get("kb_chunks", [])
        conf_score = float(evidence.get("confidence_score", 0.0))

        # Check threshold when query needs KB/external facts or files exist
        needs_kb = decision.requires_kb_or_web or state.get("has_attachments", False)
        below_threshold = (not chunks) or (conf_score < settings.confidence_threshold)

        if below_threshold and needs_kb:
            reason = (
                "No matching parts were found in the files you uploaded for this project"
                if not chunks
                else f"The matching parts were not clear enough (score {conf_score:.2f} is below {settings.confidence_threshold:.2f})"
            )
            blocks = build_missing_info_fallback_blocks(
                reason_detail=reason,
                include_think_chip=True,
                web_search_note="Think mode is off right now, so I only checked your uploaded files",
            )
            return {"blocks": blocks, "insufficient_kb": True}

        compacted_history = await compact_conversation_if_needed(state["messages"][:-1])
        effective_evidence = evidence if chunks else {
            "kb_chunks": [],
            "kb_confidence": "high",
            "confidence_score": 1.0,
            "kb_context": "",
            "web_results": [],
            "web_pages": [],
        }

        blocks, _ = await synthesize_specialist_blocks(
            query=query,
            history=compacted_history,
            decision=decision,
            evidence=effective_evidence,
            harness=harness,
            memories_context=state.get("memories_context", ""),
        )

        # Critic groundedness verification
        routing = state.get("routing", {})
        domain = state.get("domain", "general")
        if routing.get("primary_route") in {"legal", "banking", "finance"}:
            domain = routing["primary_route"]

        conf_block, disc_block, _ = await verify_groundedness(
            query=query,
            domain=domain,
            blocks=blocks,
            evidence=effective_evidence,
            harness=harness,
            requires_kb_or_web=bool(chunks) or decision.requires_kb_or_web,
            specialists=decision.specialists,
        )
        summary_text = next((b.get("text", "") for b in blocks if b.get("type") == "summary"), "")
        sugg_block = await generate_suggestions(
            query=query, summary_text=summary_text, domain=domain, harness=harness
        )

        blocks.append(conf_block.model_dump())
        blocks.append(sugg_block.model_dump())
        if disc_block is not None:
            blocks.append(disc_block.model_dump())

        return {"blocks": blocks, "insufficient_kb": False}

    async def memory_save_node(state: FastRagState, config: RunnableConfig) -> dict[str, Any]:
        if state.get("insufficient_kb"):
            return {}
        harness = _make_harness(config)
        await harness.emit_activity("memory_extract", "Updating long-term project memory...")
        query = _latest_user_text(state["messages"])
        summary_text = next(
            (b.get("text", "") for b in state.get("blocks", []) if b.get("type") == "summary"),
            "",
        )
        candidates = await mem_manager.extract_candidates(
            user_message=query,
            assistant_summary=summary_text,
            domain=state.get("domain", "general"),
        )
        for cand in candidates:
            await mem_manager.save_or_merge_candidate(
                user_id=state["user_id"],
                project_id=state["project_id"],
                source_chat_id=state["chat_id"],
                memory_type=cand["memory_type"],
                content=cand["content"],
                confidence=float(cand.get("confidence", 0.8)),
            )
        return {}

    async def finalize_output_node(state: FastRagState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        cfg = config.get("configurable", {})
        queue: asyncio.Queue | None = cfg.get("event_queue")

        blocks = list(state.get("blocks", []))
        rendered_md = blocks_to_markdown(blocks)
        if queue:
            chunk_size = 24
            for i in range(0, len(rendered_md), chunk_size):
                harness.check_cancelled()
                await queue.put({"event": "token", "data": {"text": rendered_md[i : i + chunk_size]}})
                await asyncio.sleep(0.008)
            for blk in blocks:
                await queue.put({"event": "block", "data": blk})

        return {"messages": [AIMessage(content=rendered_md)]}

    builder = StateGraph(FastRagState)
    builder.add_node("memory_read", memory_read_node)
    builder.add_node("classify", classify_node)
    builder.add_node("semantic_retrieve", semantic_retrieve_node)
    builder.add_node("synthesize_fast", synthesize_fast_node)
    builder.add_node("memory_save", memory_save_node)
    builder.add_node("finalize_output", finalize_output_node)

    builder.add_edge(START, "memory_read")
    builder.add_edge("memory_read", "classify")
    builder.add_edge("classify", "semantic_retrieve")
    builder.add_edge("semantic_retrieve", "synthesize_fast")
    builder.add_edge("synthesize_fast", "memory_save")
    builder.add_edge("memory_save", "finalize_output")
    builder.add_edge("finalize_output", END)

    return builder.compile(checkpointer=checkpointer)
