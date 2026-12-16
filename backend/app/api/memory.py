from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.core.redis_client import RedisCache, rate_limit_dependency
from app.core.scope import get_workspace_user_id
from app.memory.pii_scrubber import scrub_memory_candidate
from app.memory.qdrant_memory import (
    delete_memory_by_id,
    delete_project_memories,
    get_memory_by_id,
    list_memories,
    search_memories,
    upsert_memory,
)
from app.schemas.memory import (
    ForgetMemoryRequest,
    MemoryRecord,
    MemoryType,
    MemoryUpdateRequest,
)

router = APIRouter(prefix="/memory", tags=["memory"], dependencies=[Depends(rate_limit_dependency)])


@router.get("", response_model=list[MemoryRecord])
async def get_memories(
    request: Request,
    project_id: str | None = Query(default=None),
    memory_type: MemoryType | None = Query(default=None),
    q: str | None = Query(default=None),
    user_id: str = Depends(get_workspace_user_id),
) -> list[MemoryRecord]:
    qdrant = request.app.state.qdrant
    cache = RedisCache(request.app.state.redis)
    if q and project_id:
        return await search_memories(
            qdrant=qdrant,
            cache=cache,
            user_id=user_id,
            project_id=project_id,
            query=q,
            memory_type=memory_type,
            top_k=20,
        )
    return await list_memories(
        qdrant=qdrant,
        user_id=user_id,
        project_id=project_id,
        memory_type=memory_type,
    )


@router.patch("/{memory_id}", response_model=MemoryRecord)
async def update_memory(
    memory_id: str,
    payload: MemoryUpdateRequest,
    request: Request,
    user_id: str = Depends(get_workspace_user_id),
) -> MemoryRecord:
    qdrant = request.app.state.qdrant
    existing = await get_memory_by_id(qdrant=qdrant, user_id=user_id, memory_id=memory_id)
    if existing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")

    new_content = existing.content
    if payload.content is not None:
        scrubbed, _ = scrub_memory_candidate(payload.content)
        if not scrubbed:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Memory cannot contain only sensitive identifiers (IDs, cards, or account numbers).",
            )
        new_content = scrubbed

    return await upsert_memory(
        qdrant=qdrant,
        cache=RedisCache(request.app.state.redis),
        user_id=user_id,
        project_id=existing.project_id,
        memory_type=payload.memory_type or existing.memory_type,
        content=new_content,
        confidence=payload.confidence if payload.confidence is not None else existing.confidence,
        source_chat_id=existing.source_chat_id,
        memory_id=existing.id,
        created_at=existing.created_at,
    )


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_memory(
    memory_id: str,
    request: Request,
    user_id: str = Depends(get_workspace_user_id),
) -> None:
    deleted = await delete_memory_by_id(
        qdrant=request.app.state.qdrant, user_id=user_id, memory_id=memory_id
    )
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def clear_project_memory(
    request: Request,
    project_id: str = Query(...),
    user_id: str = Depends(get_workspace_user_id),
) -> None:
    await delete_project_memories(
        qdrant=request.app.state.qdrant, user_id=user_id, project_id=project_id
    )


@router.post("/forget")
async def forget_matching_memories(
    payload: ForgetMemoryRequest,
    request: Request,
    user_id: str = Depends(get_workspace_user_id),
) -> dict[str, int]:
    """Delete top semantically matching memories for a 'Forget this' user action."""
    qdrant = request.app.state.qdrant
    matches = await search_memories(
        qdrant=qdrant,
        cache=RedisCache(request.app.state.redis),
        user_id=user_id,
        project_id=payload.project_id,
        query=payload.query,
        top_k=5,
    )
    deleted_count = 0
    for mem in matches:
        if mem.score is not None and mem.score >= 0.45:
            if await delete_memory_by_id(qdrant=qdrant, user_id=user_id, memory_id=mem.id):
                deleted_count += 1
    return {"deleted_count": deleted_count}
