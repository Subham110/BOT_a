import os
from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Legal-Banking-Finance RAG API"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    # Groq LLM (strictly Groq only)
    groq_api_key: str = ""
    groq_model_main: str = "llama-3.3-70b-versatile"
    groq_model_fast: str = "llama-3.1-8b-instant"
    groq_model_vision: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    groq_model_stt: str = "whisper-large-v3"

    # Voice input limits & tuning
    voice_max_seconds: int = 60
    voice_max_mb: int = 10
    voice_rate_limit_per_min: int = 20
    voice_confidence_threshold: float = 0.55

    # Local embeddings & reranker
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embedding_model: str = "Qdrant/bm25"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    embedding_threads: int = 2
    embedding_batch_size: int = 16
    ingestion_timeout_seconds: int = 300

    # Web search
    web_search_provider: Literal["duckduckgo", "tavily"] = "duckduckgo"
    tavily_api_key: str = ""

    # Infrastructure
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_knowledge_collection: str = "knowledge_chunks"
    qdrant_memory_collection: str = "long_term_memory"
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite+aiosqlite:///./data/app.db"

    # Workspace & upload limits
    default_user_id: str = "default"
    bot_default_name: str = "BOT"
    max_upload_mb: int = 25
    upload_dir: str = "./uploads"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    cors_origin_regex: str = r"^https://[a-zA-Z0-9-]+\.vercel\.app$"

    # Agent harness & Think mode tuning
    max_agent_steps: int = 10
    agent_timeout_seconds: int = 90
    rate_limit_requests_per_minute: int = 60

    fast_top_k: int = 7
    rerank_top_n: int = 5
    confidence_threshold: float = 0.45
    research_max_steps: int = 18
    research_max_subquestions: int = 4
    research_max_reflections: int = 2
    research_timeout_sec: int = 180
    research_rate_limit_per_minute: int = 15

    @model_validator(mode="after")
    def _apply_serverless_defaults(self) -> "Settings":
        # Vercel Functions mount source under read-only /var/task; /tmp is the writable filesystem.
        if os.getenv("VERCEL") == "1":
            if self.upload_dir == "./uploads":
                self.upload_dir = "/tmp/uploads"
            if self.database_url == "sqlite+aiosqlite:///./data/app.db":
                self.database_url = "sqlite+aiosqlite:////tmp/data/app.db"
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        for env_key in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
            host = os.getenv(env_key, "").strip()
            if host:
                origin = host if host.startswith(("http://", "https://")) else f"https://{host}"
                if origin not in origins:
                    origins.append(origin)
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
