from typing import Any, Literal

from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq

from app.core.config import get_settings

ModelTier = Literal["main", "fast", "vision"]


def ensure_groq_configured() -> str:
    settings = get_settings()
    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY is not configured. Set it in .env.")
    return settings.groq_api_key


def get_groq_llm(
    tier: ModelTier = "main",
    *,
    streaming: bool = True,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    json_mode: bool = False,
) -> ChatGroq:
    """Return a strictly Groq-backed ChatGroq model instance."""
    settings = get_settings()
    api_key = ensure_groq_configured()

    model_map = {
        "main": settings.groq_model_main,
        "fast": settings.groq_model_fast,
        "vision": settings.groq_model_vision,
    }
    extra_kwargs: dict[str, Any] = {}
    if json_mode and not streaming:
        extra_kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return ChatGroq(
        model=model_map[tier],
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
        **extra_kwargs,
    )


async def ainvoke_json_fallback(
    messages: list[BaseMessage],
    *,
    tier: ModelTier = "main",
    temperature: float = 0.15,
    max_tokens: int = 2048,
):
    """Invoke Groq in JSON-object mode, falling back cleanly if the model rejects response_format."""
    try:
        llm = get_groq_llm(
            tier=tier,
            streaming=False,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return await llm.ainvoke(messages)
    except Exception as exc:
        err_str = str(exc).lower()
        if any(k in err_str for k in ("response_format", "json_validate_failed", "json_object", "400")):
            llm = get_groq_llm(
                tier=tier,
                streaming=False,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
            )
            return await llm.ainvoke(messages)
        raise
