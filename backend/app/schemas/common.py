from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


DomainType = Literal["general", "legal", "banking", "finance"]


class AppSettingsResponse(BaseModel):
    user_id: str
    bot_name: str
    theme: Literal["light", "dark"]
    confirm_memory_writes: bool
    updated_at: datetime


class AppSettingsUpdate(BaseModel):
    bot_name: str | None = Field(default=None, min_length=1, max_length=64)
    theme: Literal["light", "dark"] | None = None
    confirm_memory_writes: bool | None = None
