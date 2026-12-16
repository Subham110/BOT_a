from datetime import datetime

from pydantic import BaseModel, ConfigDict


class FileRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    user_id: str
    file_name: str
    content_type: str
    file_ext: str
    size_bytes: int
    domain: str
    status: str
    progress: int = 0
    stage: str = "queued"
    chunk_count: int
    injection_flagged: bool
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class FileStatusResponse(BaseModel):
    id: str
    file_name: str
    status: str
    progress: int = 0
    stage: str = "queued"
    chunk_count: int
    injection_flagged: bool
    error_message: str | None = None
    updated_at: datetime
