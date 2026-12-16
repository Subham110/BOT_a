from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.common import DomainType


class ChatStreamRequest(BaseModel):
    message: str = Field(min_length=1, max_length=16000)
    file_ids: list[str] = Field(default_factory=list)
    attachment_ids: list[str] = Field(default_factory=list)
    domain: DomainType | None = None
    mode: Literal["fast", "research"] = "fast"

    @property
    def resolved_file_ids(self) -> list[str]:
        return list(dict.fromkeys([*self.file_ids, *self.attachment_ids]))


class ResumeStreamRequest(BaseModel):
    action: Literal["approve", "edit", "reject"]
    edited_content: str | None = Field(default=None, max_length=8000)
    note: str | None = Field(default=None, max_length=1000)


class StopStreamResponse(BaseModel):
    chat_id: str
    stopped: bool
