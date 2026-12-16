from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatCreate(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=200)
    think_mode: bool = False


class ChatUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    think_mode: bool | None = None


class ChatRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    user_id: str
    title: str
    think_mode: bool = False
    created_at: datetime
    updated_at: datetime


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    chat_id: str
    project_id: str
    user_id: str
    role: str
    content: str
    blocks_json: str | None = None
    attachments_json: str | None = None
    status: str
    mode: Literal["fast", "research"] = "fast"
    research_meta_json: str | None = None
    created_at: datetime


class MessageCreate(BaseModel):
    role: str = Field(default="user", pattern="^(user|assistant|system)$")
    content: str = Field(min_length=1)
    blocks: list[dict[str, Any]] | None = None
