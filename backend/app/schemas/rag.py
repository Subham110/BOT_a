from pydantic import BaseModel, Field

from app.schemas.common import DomainType


class RetrievedChunk(BaseModel):
    chunk_id: str
    file_id: str
    file_name: str
    domain: str
    page_or_sheet: str
    chunk_index: int
    text: str
    score: float
    rerank_score: float | None = None
    injection_flagged: bool = False


class RagSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    domain: DomainType | None = None
    top_k: int = Field(default=6, ge=1, le=20)


class RagSearchResponse(BaseModel):
    query: str
    project_id: str
    confidence: str
    confidence_score: float = 0.0
    search_mode: str = "semantic"
    chunks: list[RetrievedChunk]
    cached: bool = False
