from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

MemoryType = Literal["semantic", "episodic", "procedural"]


class MemoryRecord(BaseModel):
    id: str
    user_id: str
    project_id: str
    memory_type: MemoryType
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    source_chat_id: str = ""
    created_at: datetime
    updated_at: datetime
    score: float | None = None


class MemoryUpdateRequest(BaseModel):
    content: str | None = Field(default=None, min_length=2, max_length=2000)
    memory_type: MemoryType | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ForgetMemoryRequest(BaseModel):
    project_id: str
    query: str = Field(min_length=1, max_length=1000)
