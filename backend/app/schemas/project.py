from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import DomainType


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    domain: DomainType = "general"
    description: str = Field(default="", max_length=2000)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    domain: DomainType | None = None
    description: str | None = Field(default=None, max_length=2000)


class ProjectRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    name: str
    domain: str
    description: str
    created_at: datetime
    updated_at: datetime
