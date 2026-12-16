import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.projects import get_owned_project
from app.core.database import Chat, Message, get_db, utc_now
from app.core.redis_client import rate_limit_dependency
from app.core.scope import get_workspace_user_id
from app.schemas.chat import ChatCreate, ChatRead, ChatUpdate, MessageCreate, MessageRead

router = APIRouter(tags=["chats"], dependencies=[Depends(rate_limit_dependency)])


async def get_owned_chat(db: AsyncSession, chat_id: str, user_id: str) -> Chat:
    result = await db.execute(select(Chat).where(Chat.id == chat_id, Chat.user_id == user_id))
    chat = result.scalar_one_or_none()
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")
    return chat


@router.post("/projects/{project_id}/chats", response_model=ChatRead, status_code=status.HTTP_201_CREATED)
async def create_chat(
    project_id: str,
    payload: ChatCreate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> Chat:
    await get_owned_project(db, project_id, user_id)
    chat = Chat(
        project_id=project_id,
        user_id=user_id,
        title=payload.title.strip(),
        think_mode=payload.think_mode,
    )
    db.add(chat)
    await db.commit()
    await db.refresh(chat)
    return chat


@router.get("/projects/{project_id}/chats", response_model=list[ChatRead])
async def list_project_chats(
    project_id: str,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> list[Chat]:
    await get_owned_project(db, project_id, user_id)
    result = await db.execute(
        select(Chat)
        .where(Chat.project_id == project_id, Chat.user_id == user_id)
        .order_by(Chat.updated_at.desc())
    )
    return list(result.scalars().all())


@router.patch("/chats/{chat_id}", response_model=ChatRead)
async def update_chat(
    chat_id: str,
    payload: ChatUpdate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> Chat:
    chat = await get_owned_chat(db, chat_id, user_id)
    if payload.title is not None:
        chat.title = payload.title.strip()
    if payload.think_mode is not None:
        chat.think_mode = payload.think_mode
    chat.updated_at = utc_now()
    await db.commit()
    await db.refresh(chat)
    return chat


@router.delete("/chats/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(
    chat_id: str,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> None:
    chat = await get_owned_chat(db, chat_id, user_id)
    await db.delete(chat)
    await db.commit()


@router.get("/chats/{chat_id}/messages", response_model=list[MessageRead])
async def list_chat_messages(
    chat_id: str,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> list[Message]:
    await get_owned_chat(db, chat_id, user_id)
    result = await db.execute(
        select(Message)
        .where(Message.chat_id == chat_id, Message.user_id == user_id)
        .order_by(Message.created_at.asc())
    )
    return list(result.scalars().all())


@router.post("/chats/{chat_id}/messages", response_model=MessageRead, status_code=status.HTTP_201_CREATED)
async def append_chat_message(
    chat_id: str,
    payload: MessageCreate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> Message:
    chat = await get_owned_chat(db, chat_id, user_id)
    msg = Message(
        chat_id=chat.id,
        project_id=chat.project_id,
        user_id=user_id,
        role=payload.role,
        content=payload.content,
        blocks_json=json.dumps(payload.blocks) if payload.blocks is not None else None,
        status="complete",
    )
    chat.updated_at = utc_now()
    db.add(msg)
    await db.commit()
    await db.refresh(msg)
    return msg
