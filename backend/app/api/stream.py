import asyncio
import json
import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import NodeCancelledError
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.multi_agent_graph import get_graph_for_mode
from app.agents.single_rag_agent import generate_chat_title
from app.api.chats import get_owned_chat
from app.api.projects import get_owned_project
from app.core.config import get_settings
from app.core.database import AppSettings, Chat, IngestedFile, Message, get_db, get_session_factory, utc_now
from app.core.redis_client import enforce_rate_limit, rate_limit_dependency
from app.core.scope import get_workspace_user_id
from app.schemas.stream import ChatStreamRequest, ResumeStreamRequest, StopStreamResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["stream"])


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _cancel_key(user_id: str, chat_id: str) -> str:
    return f"cancel:{user_id}:{chat_id}"


def _interrupt_mode_key(user_id: str, chat_id: str) -> str:
    return f"interrupt_mode:{user_id}:{chat_id}"


def _research_partial_key(user_id: str, chat_id: str) -> str:
    return f"research_partial:{user_id}:{chat_id}"


async def _safe_redis_get(redis: Any, key: str) -> str | None:
    try:
        return await redis.get(key)
    except Exception as exc:
        logger.warning("Redis GET skipped (%s): %s", key, exc)
        return None


async def _safe_redis_set(redis: Any, key: str, value: str, *, ex: int) -> None:
    try:
        await redis.set(key, value, ex=ex)
    except Exception as exc:
        logger.warning("Redis SET skipped (%s): %s", key, exc)


async def _safe_redis_delete(redis: Any, key: str) -> None:
    try:
        await redis.delete(key)
    except Exception as exc:
        logger.warning("Redis DELETE skipped (%s): %s", key, exc)


async def _safe_redis_exists(redis: Any, key: str) -> bool:
    try:
        return bool(await redis.exists(key))
    except Exception as exc:
        logger.warning("Redis EXISTS skipped (%s): %s", key, exc)
        return False


async def _run_sse_graph(
    *,
    request: Request,
    chat_id: str,
    project_id: str,
    user_id: str,
    graph_input: Any,
    is_first_turn: bool,
    original_message_for_title: str | None,
    mode: str = "fast",
    is_resume: bool = False,
) -> StreamingResponse:
    redis = request.app.state.redis
    qdrant = request.app.state.qdrant
    await _safe_redis_delete(redis, _cancel_key(user_id, chat_id))

    if not hasattr(request.app.state, "active_streams"):
        request.app.state.active_streams = {}

    stream_key = f"{user_id}:{chat_id}"
    event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    cancel_event = asyncio.Event()
    accumulated_tokens: list[str] = []
    emitted_blocks: list[dict[str, Any]] = []
    interrupt_payload: dict[str, Any] | None = None

    research_todos: list[dict[str, Any]] = []
    research_sources: list[dict[str, Any]] = []
    started_monotonic = time.monotonic()
    prior_elapsed = 0.0
    if is_resume:
        raw_partial = await _safe_redis_get(redis, _research_partial_key(user_id, chat_id))
        if raw_partial:
            try:
                partial = json.loads(raw_partial)
                research_todos = list(partial.get("todos", []))
                research_sources = list(partial.get("sources", []))
                prior_elapsed = float(partial.get("elapsed_sec", 0.0))
            except Exception:
                pass
    else:
        await _safe_redis_delete(redis, _research_partial_key(user_id, chat_id))

    async def run_graph_task() -> None:
        nonlocal interrupt_payload
        try:
            graph = get_graph_for_mode(mode, qdrant=qdrant, redis=redis)
            thread_id = f"{user_id}:{project_id}:{chat_id}:{mode}"
            result = await graph.ainvoke(
                graph_input,
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "event_queue": event_queue,
                        "cancel_event": cancel_event,
                    }
                },
            )
            interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
            if interrupts:
                first_int = interrupts[0]
                val = getattr(first_int, "value", first_int)
                int_id = getattr(first_int, "id", "")
                if isinstance(val, dict):
                    interrupt_payload = {"interrupt_id": int_id, **val}
                else:
                    interrupt_payload = {"interrupt_id": int_id, "reason": str(val)}
                await _safe_redis_set(redis, _interrupt_mode_key(user_id, chat_id), mode, ex=3600)
                await event_queue.put({"event": "interrupt", "data": interrupt_payload})
            else:
                await _safe_redis_delete(redis, _interrupt_mode_key(user_id, chat_id))
        except (asyncio.CancelledError, NodeCancelledError):
            await event_queue.put({"event": "_cancelled", "data": {}})
        except Exception as exc:
            logger.exception("Streaming error for chat_id=%s mode=%s", chat_id, mode)
            await event_queue.put({"event": "error", "data": {"message": str(exc)}})
        finally:
            await event_queue.put(None)

    graph_task = asyncio.create_task(run_graph_task())
    request.app.state.active_streams[stream_key] = {
        "task": graph_task,
        "cancel_event": cancel_event,
    }

    async def event_generator():
        status_final = "complete"
        session_factory = get_session_factory()
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    graph_task.cancel()
                    status_final = "stopped"
                    break

                if await _safe_redis_get(redis, _cancel_key(user_id, chat_id)) == "1":
                    cancel_event.set()
                    graph_task.cancel()
                    status_final = "stopped"

                try:
                    item = await asyncio.wait_for(event_queue.get(), timeout=0.35)
                except asyncio.TimeoutError:
                    continue

                if item is None:
                    break

                ev_name = item["event"]
                ev_data = item["data"]
                if ev_name == "_cancelled":
                    status_final = "stopped"
                    break
                if ev_name == "error":
                    status_final = "error"
                    yield _sse_frame("error", ev_data)
                    break
                if ev_name == "interrupt":
                    status_final = "interrupted"
                elif ev_name == "token":
                    accumulated_tokens.append(ev_data["text"])
                elif ev_name in ("block", "report_section"):
                    emitted_blocks.append(ev_data)
                elif ev_name == "plan":
                    research_todos.clear()
                    research_todos.extend(ev_data.get("todos", []))
                elif ev_name == "plan_update":
                    tid = ev_data.get("id")
                    tstatus = ev_data.get("status")
                    for td in research_todos:
                        if td.get("id") == tid:
                            td["status"] = tstatus
                elif ev_name == "source_found":
                    research_sources.append(ev_data)

                yield _sse_frame(ev_name, ev_data)

            elapsed_sec = round(prior_elapsed + max(0.0, time.monotonic() - started_monotonic), 1)
            if status_final == "interrupted":
                if research_todos or research_sources:
                    await _safe_redis_set(
                        redis,
                        _research_partial_key(user_id, chat_id),
                        json.dumps(
                            {
                                "todos": research_todos,
                                "sources": research_sources,
                                "elapsed_sec": elapsed_sec,
                            }
                        ),
                        ex=3600,
                    )
                yield _sse_frame("done", {"message_id": "", "status": "interrupted"})
                return

            research_meta_str: str | None = None
            if research_todos or research_sources:
                research_meta_str = json.dumps(
                    {
                        "todos": research_todos,
                        "sources": research_sources,
                        "source_count": len(research_sources),
                        "elapsed_sec": elapsed_sec,
                    }
                )
            await _safe_redis_delete(redis, _research_partial_key(user_id, chat_id))

            assistant_text = "".join(accumulated_tokens).strip()
            if status_final == "stopped" and not assistant_text:
                assistant_text = "[Generation stopped]"
            elif status_final == "stopped":
                assistant_text = f"{assistant_text}\n\n[Generation stopped]"

            msg_id = ""
            if assistant_text or emitted_blocks or status_final != "error":
                async with session_factory() as save_db:
                    assistant_msg = Message(
                        chat_id=chat_id,
                        project_id=project_id,
                        user_id=user_id,
                        role="assistant",
                        content=assistant_text,
                        blocks_json=json.dumps(emitted_blocks) if emitted_blocks else None,
                        status=status_final,
                        mode=mode,
                        research_meta_json=research_meta_str,
                    )
                    save_db.add(assistant_msg)
                    db_chat = (
                        await save_db.execute(select(Chat).where(Chat.id == chat_id))
                    ).scalar_one_or_none()
                    if db_chat:
                        db_chat.updated_at = utc_now()
                        if (
                            is_first_turn
                            and original_message_for_title
                            and db_chat.title == "New Chat"
                            and status_final == "complete"
                        ):
                            new_title = await generate_chat_title(original_message_for_title)
                            db_chat.title = new_title
                            yield _sse_frame("title_updated", {"chat_id": chat_id, "title": new_title})
                    await save_db.commit()
                    await save_db.refresh(assistant_msg)
                    msg_id = assistant_msg.id

            yield _sse_frame("done", {"message_id": msg_id, "status": status_final})
        finally:
            cancel_event.set()
            if not graph_task.done():
                graph_task.cancel()
            request.app.state.active_streams.pop(stream_key, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@router.post("/chats/{chat_id}/stop", response_model=StopStreamResponse)
async def stop_chat_stream(
    chat_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> StopStreamResponse:
    await get_owned_chat(db, chat_id, user_id)
    await _safe_redis_set(request.app.state.redis, _cancel_key(user_id, chat_id), "1", ex=60)

    active: dict[str, dict[str, Any]] = getattr(request.app.state, "active_streams", {})
    entry = active.get(f"{user_id}:{chat_id}")
    stopped = False
    if entry:
        cancel_event: asyncio.Event | None = entry.get("cancel_event")
        task: asyncio.Task | None = entry.get("task")
        if cancel_event:
            cancel_event.set()
        if task and not task.done():
            task.cancel()
        stopped = True
    return StopStreamResponse(chat_id=chat_id, stopped=stopped)


@router.post("/chats/{chat_id}/stream", dependencies=[Depends(rate_limit_dependency)])
async def stream_chat(
    chat_id: str,
    payload: ChatStreamRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
):
    chat = await get_owned_chat(db, chat_id, user_id)
    project = await get_owned_project(db, chat.project_id, user_id)
    effective_domain = payload.domain or project.domain or "general"
    mode = payload.mode

    if mode == "research":
        settings = get_settings()
        await enforce_rate_limit(
            request,
            user_id,
            limit=settings.research_rate_limit_per_minute,
            scope="research",
        )

    app_settings_row = (
        await db.execute(select(AppSettings).where(AppSettings.user_id == user_id))
    ).scalar_one_or_none()
    confirm_mem = bool(app_settings_row.confirm_memory_writes) if app_settings_row else False

    req_file_ids = payload.resolved_file_ids
    attachments_meta: list[dict[str, str]] = []
    if req_file_ids:
        res = await db.execute(
            select(IngestedFile).where(
                IngestedFile.id.in_(req_file_ids),
                IngestedFile.project_id == project.id,
                IngestedFile.user_id == user_id,
            )
        )
        attachments_meta = [
            {"id": f.id, "file_name": f.file_name, "status": f.status} for f in res.scalars().all()
        ]

    existing_msgs = await db.execute(select(Message.id).where(Message.chat_id == chat.id).limit(1))
    is_first_turn = existing_msgs.scalar_one_or_none() is None

    user_msg = Message(
        chat_id=chat.id,
        project_id=project.id,
        user_id=user_id,
        role="user",
        content=payload.message.strip(),
        attachments_json=json.dumps(attachments_meta) if attachments_meta else None,
        status="complete",
        mode=mode,
    )
    chat.think_mode = mode == "research"
    chat.updated_at = utc_now()
    db.add(user_msg)
    await db.commit()

    user_prompt = payload.message.strip()
    if attachments_meta:
        names = ", ".join(a["file_name"] for a in attachments_meta)
        user_prompt = f"[Attached files: {names}]\n{user_prompt}"

    target_thread_id = f"{user_id}:{project.id}:{chat_id}:{mode}"
    has_checkpoint = await _safe_redis_exists(request.app.state.redis, f"lg:ns:{target_thread_id}")
    graph_messages: list[Any] = []
    if not has_checkpoint:
        prior_rows = (
            await db.execute(
                select(Message)
                .where(Message.chat_id == chat.id, Message.id != user_msg.id)
                .order_by(Message.created_at.desc())
                .limit(8)
            )
        ).scalars().all()
        for pm in reversed(prior_rows):
            if pm.role == "user":
                graph_messages.append(HumanMessage(content=pm.content))
            elif pm.role == "assistant":
                graph_messages.append(AIMessage(content=pm.content))
    graph_messages.append(HumanMessage(content=user_prompt))

    return await _run_sse_graph(
        request=request,
        chat_id=chat_id,
        project_id=project.id,
        user_id=user_id,
        graph_input={
            "messages": graph_messages,
            "user_id": user_id,
            "project_id": project.id,
            "chat_id": chat_id,
            "domain": effective_domain,
            "file_ids": req_file_ids,
            "has_attachments": bool(attachments_meta),
            "confirm_memory_writes": confirm_mem,
        },
        is_first_turn=is_first_turn,
        original_message_for_title=payload.message,
        mode=mode,
    )


@router.post("/chats/{chat_id}/resume", dependencies=[Depends(rate_limit_dependency)])
async def resume_chat_stream(
    chat_id: str,
    payload: ResumeStreamRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
):
    chat = await get_owned_chat(db, chat_id, user_id)
    project = await get_owned_project(db, chat.project_id, user_id)
    paused_mode = await _safe_redis_get(request.app.state.redis, _interrupt_mode_key(user_id, chat_id)) or (
        "research" if chat.think_mode else "fast"
    )

    # Check if chat still has default title
    first_user_msg = (
        await db.execute(
            select(Message.content)
            .where(Message.chat_id == chat.id, Message.role == "user")
            .order_by(Message.created_at.asc())
            .limit(1)
        )
    ).scalar_one_or_none()

    return await _run_sse_graph(
        request=request,
        chat_id=chat_id,
        project_id=project.id,
        user_id=user_id,
        graph_input=Command(resume=payload.model_dump()),
        is_first_turn=(chat.title == "New Chat" and bool(first_user_msg)),
        original_message_for_title=first_user_msg,
        mode=paused_mode,
        is_resume=True,
    )
