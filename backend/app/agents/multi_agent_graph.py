import asyncio
import logging
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from app.agents.checkpointer import AsyncPlainRedisSaver
from app.agents.critic import verify_groundedness
from app.agents.deep_agent import run_deep_agent
from app.agents.guardrails import validate_user_input
from app.agents.harness import AgentHarness
from app.agents.hitl import (
    check_high_stakes_recommendation,
    check_low_confidence_or_conflict,
    check_sensitive_web_search,
)
from app.agents.specialists import gather_evidence, synthesize_specialist_blocks
from app.agents.suggestion import generate_suggestions
from app.agents.supervisor import RoutingDecision, classify_request
from app.core.redis_client import RedisCache
from app.memory.compactor import compact_conversation_if_needed
from app.memory.manager import MemoryManager
from app.memory.qdrant_memory import search_memories
from app.schemas.response_blocks import blocks_to_markdown
from app.tools.finance_calc import make_finance_calc_tool
from app.tools.kb_tools import make_kb_search_tool
from app.tools.page_reader import make_page_reader_tool
from app.tools.registry import ToolRegistry
from app.tools.web_search import make_web_search_tool

logger = logging.getLogger(__name__)


class MultiAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    project_id: str
    chat_id: str
    domain: str
    has_attachments: bool
    confirm_memory_writes: bool

    memories_context: str
    routing: dict[str, Any]
    allow_web_search: bool
    search_query_override: str
    deep_workspace: dict[str, Any]
    evidence: dict[str, Any]
    blocks: list[dict[str, Any]]
    confidence: str
    conflicts_detected: bool
    rejected_by_human: bool
    memory_candidates: list[dict[str, Any]]
    memory_has_overwrite: bool


def _build_registry(
    *, qdrant: AsyncQdrantClient, cache: RedisCache, user_id: str, project_id: str
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        make_kb_search_tool(qdrant=qdrant, cache=cache, user_id=user_id, project_id=project_id)
    )
    registry.register(make_web_search_tool(cache=cache))
    registry.register(make_page_reader_tool())
    registry.register(make_finance_calc_tool())
    return registry


def _latest_user_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def build_multi_agent_graph(qdrant: AsyncQdrantClient, redis: Redis):
    checkpointer = AsyncPlainRedisSaver(redis=redis)
    cache = RedisCache(redis)
    mem_manager = MemoryManager(qdrant=qdrant, cache=cache)

    def _make_harness(config: RunnableConfig) -> AgentHarness:
        cfg = config.get("configurable", {})
        return AgentHarness(
            event_queue=cfg.get("event_queue"),
            cancel_event=cfg.get("cancel_event"),
        )

    async def memory_read_node(state: MultiAgentState, config: RunnableConfig) -> dict[str, Any]:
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
        if memories:
            mem_lines = [
                f"- [{m.memory_type}, conf={m.confidence:.2f}] {m.content}" for m in memories
            ]
            mem_ctx = "\n".join(mem_lines)
        else:
            mem_ctx = ""

        return {
            "memories_context": mem_ctx,
            "allow_web_search": True,
            "search_query_override": "",
            "rejected_by_human": False,
        }

    async def supervisor_node(state: MultiAgentState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        query = _latest_user_text(state["messages"])
        await harness.emit_activity("supervisor", "Routing request to domain specialist(s)...")

        decision = await harness.run_with_retry(
            "supervisor_classify",
            lambda: classify_request(
                query=query,
                project_domain=state.get("domain", "general"),
                has_attachments=state.get("has_attachments", False),
            ),
            retries=1,
            timeout=20.0,
            payload_for_guard={"q": query[:100]},
        )
        labels = "Deep Agent" if decision.is_complex_deep_task else ", ".join(
            s.capitalize() for s in decision.specialists
        )
        await harness.emit_activity("route_selected", f"Assigned to: {labels}")
        return {"routing": decision.model_dump()}

    async def web_gate_node(state: MultiAgentState) -> dict[str, Any]:
        """HITL Gate 1: Pause if web search may run on sensitive/confidential content."""
        decision = RoutingDecision(**state["routing"])
        query = _latest_user_text(state["messages"])
        might_search = decision.needs_web_search or "search" in decision.specialists
        if not might_search:
            return {"allow_web_search": True, "search_query_override": ""}

        is_sensitive, reason = check_sensitive_web_search(query)
        if not is_sensitive:
            return {"allow_web_search": True, "search_query_override": ""}

        human_decision = interrupt(
            {
                "category": "sensitive_web_search",
                "reason": reason,
                "reasoning": f"Supervisor planned web search for: '{query[:180]}'.",
                "proposed_action": "Run live web search with this query",
                "editable_content": query,
                "sources": [],
            }
        )
        action = (human_decision or {}).get("action", "approve") if isinstance(human_decision, dict) else "approve"
        if action == "reject":
            return {"allow_web_search": False, "search_query_override": ""}
        if action == "edit" and isinstance(human_decision, dict) and human_decision.get("edited_content"):
            return {
                "allow_web_search": True,
                "search_query_override": str(human_decision["edited_content"]).strip(),
            }
        return {"allow_web_search": True, "search_query_override": ""}

    async def execute_agents_node(state: MultiAgentState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        raw_query = _latest_user_text(state["messages"])
        effective_query = state.get("search_query_override") or raw_query
        decision = RoutingDecision(**state["routing"])
        compacted_history = await compact_conversation_if_needed(state["messages"][:-1])

        registry = _build_registry(
            qdrant=qdrant, cache=cache, user_id=state["user_id"], project_id=state["project_id"]
        )

        if decision.is_complex_deep_task or decision.primary_route == "deep":
            deep_res = await run_deep_agent(
                query=effective_query,
                history=compacted_history,
                project_domain=state.get("domain", "general"),
                memories_context=state.get("memories_context", ""),
                allow_web_search=state.get("allow_web_search", True),
                registry=registry,
                harness=harness,
            )
            return {
                "deep_workspace": {
                    "todos": deep_res["todos"],
                    "files": list(deep_res["workspace_files"].keys()),
                },
                "blocks": deep_res["blocks"],
                "evidence": deep_res["evidence"],
                "confidence": deep_res["evidence"]["kb_confidence"],
            }

        evidence = await gather_evidence(
            query=effective_query,
            decision=decision,
            project_domain=state.get("domain", "general"),
            registry=registry,
            harness=harness,
            allow_web_search=state.get("allow_web_search", True),
        )
        blocks, _ = await synthesize_specialist_blocks(
            query=raw_query,
            history=compacted_history,
            decision=decision,
            evidence=evidence,
            harness=harness,
            memories_context=state.get("memories_context", ""),
        )
        return {
            "deep_workspace": {},
            "evidence": {
                "kb_chunks": evidence["kb_chunks"],
                "kb_confidence": evidence["kb_confidence"],
                "kb_context": evidence["kb_context"],
                "web_results": evidence["web_results"],
            },
            "blocks": blocks,
            "confidence": evidence["kb_confidence"],
        }

    async def critic_node(state: MultiAgentState, config: RunnableConfig) -> dict[str, Any]:
        harness = _make_harness(config)
        query = _latest_user_text(state["messages"])
        routing = state.get("routing", {})
        domain = state.get("domain", "general")
        if routing.get("primary_route") in {"legal", "banking", "finance"}:
            domain = routing["primary_route"]

        blocks = list(state.get("blocks", []))
        evidence = state.get("evidence", {})

        conf_block, disc_block, conflicts = await verify_groundedness(
            query=query,
            domain=domain,
            blocks=blocks,
            evidence=evidence,
            harness=harness,
            requires_kb_or_web=bool(routing.get("requires_kb_or_web", True)),
            specialists=routing.get("specialists", []),
        )
        if disc_block is not None:
            blocks.append(disc_block.model_dump())

        return {
            "blocks": blocks,
            "confidence": conf_block.level,
            "conflicts_detected": conflicts,
        }

    async def review_gate_node(state: MultiAgentState) -> dict[str, Any]:
        """HITL Gate 2 & 3: Pause on low confidence / source conflicts OR high-stakes recommendation."""
        query = _latest_user_text(state["messages"])
        blocks = list(state.get("blocks", []))
        evidence = state.get("evidence", {})
        confidence = state.get("confidence", "medium")
        conflicts = bool(state.get("conflicts_detected", False))

        requires_kb = bool(state.get("routing", {}).get("requires_kb_or_web", True))
        low_conf, low_reason = (
            check_low_confidence_or_conflict(
                confidence_level=confidence,
                conflicts_detected=conflicts,
                has_kb_chunks=bool(evidence.get("kb_chunks")),
                has_web_results=bool(evidence.get("web_results")),
            )
            if requires_kb or conflicts
            else (False, "")
        )
        high_stakes, hs_reason = check_high_stakes_recommendation(query, blocks)

        if not low_conf and not high_stakes:
            return {}

        category = "low_confidence_or_conflict" if low_conf else "high_stakes_recommendation"
        reason = low_reason if low_conf else hs_reason
        summary_text = next((b.get("text", "") for b in blocks if b.get("type") == "summary"), "")
        sources = [
            f"{c['file_name']} ({c['page_or_sheet']})" for c in evidence.get("kb_chunks", [])[:4]
        ]

        human_decision = interrupt(
            {
                "category": category,
                "reason": reason,
                "reasoning": "Conflicting source statements detected." if low_conf else "High-stakes recommendation review requested.",
                "proposed_action": "Deliver this legal/financial response to the chat",
                "editable_content": summary_text,
                "sources": sources,
            }
        )
        if not isinstance(human_decision, dict):
            return {}

        action = human_decision.get("action", "approve")
        if action == "reject":
            return {
                "rejected_by_human": True,
                "blocks": [
                    {
                        "type": "summary",
                        "text": "Response delivery was rejected during human review. Please refine your prompt or upload additional documents.",
                    }
                ],
            }
        if action == "edit" and human_decision.get("edited_content"):
            edited = str(human_decision["edited_content"]).strip()
            updated_blocks = []
            replaced = False
            for b in blocks:
                if b.get("type") == "summary" and not replaced:
                    updated_blocks.append({**b, "text": edited})
                    replaced = True
                else:
                    updated_blocks.append(b)
            if not replaced:
                updated_blocks.insert(0, {"type": "summary", "text": edited})
            return {"blocks": updated_blocks}

        return {}

    async def memory_prepare_node(state: MultiAgentState, config: RunnableConfig) -> dict[str, Any]:
        if state.get("rejected_by_human"):
            return {"memory_candidates": [], "memory_has_overwrite": False}

        harness = _make_harness(config)
        await harness.emit_activity("memory_extract", "Evaluating durable facts for long-term memory...")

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
        return {"memory_candidates": candidates, "memory_has_overwrite": False}

    async def memory_gate_node(state: MultiAgentState) -> dict[str, Any]:
        """Automatically save/merge PII-scrubbed long-term memories without requiring approval."""
        candidates = state.get("memory_candidates", [])
        if not candidates:
            return {}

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

    async def finalize_output_node(state: MultiAgentState, config: RunnableConfig) -> dict[str, Any]:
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

    builder = StateGraph(MultiAgentState)
    builder.add_node("memory_read", memory_read_node)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("web_gate", web_gate_node)
    builder.add_node("execute_agents", execute_agents_node)
    builder.add_node("critic_verify", critic_node)
    builder.add_node("review_gate", review_gate_node)
    builder.add_node("memory_prepare", memory_prepare_node)
    builder.add_node("memory_gate", memory_gate_node)
    builder.add_node("finalize_output", finalize_output_node)

    builder.add_edge(START, "memory_read")
    builder.add_edge("memory_read", "supervisor")
    builder.add_edge("supervisor", "web_gate")
    builder.add_edge("web_gate", "execute_agents")
    builder.add_edge("execute_agents", "critic_verify")
    builder.add_edge("critic_verify", "review_gate")
    builder.add_edge("review_gate", "memory_prepare")
    builder.add_edge("memory_prepare", "memory_gate")
    builder.add_edge("memory_gate", "finalize_output")
    builder.add_edge("finalize_output", END)

    return builder.compile(checkpointer=checkpointer)


def get_graph_for_mode(mode: str, qdrant: AsyncQdrantClient, redis: Redis):
    """
    Route chat execution:
    - mode == 'fast' (Think OFF): Deep Agent over Qdrant RAG only (enable_web_search=False).
    - mode == 'research' (Think ON): Deep Agent + Online Search + Deep Research (enable_web_search=True).
    """
    from app.agents.deep_research_graph import build_deep_research_graph

    return build_deep_research_graph(
        qdrant=qdrant,
        redis=redis,
        enable_web_search=(mode == "research"),
    )
