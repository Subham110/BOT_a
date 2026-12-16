import hashlib
import logging

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.agents.guardrails import mask_pii
from app.core.config import get_settings
from app.core.redis_client import RedisCache, enforce_rate_limit, get_redis
from app.core.scope import get_workspace_user_id
from app.schemas.voice import VoiceTranscribeResponse
from app.tools.voice_transcribe import (
    normalize_language_hint,
    process_voice_audio,
    validate_audio_upload,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/voice", tags=["voice"])


@router.post("/transcribe", response_model=VoiceTranscribeResponse)
async def transcribe_voice(
    request: Request,
    audio: UploadFile = File(...),
    language_hint: str | None = Form(default="auto"),
    duration_sec: float | None = Form(default=None),
    peak_level: float | None = Form(default=None),
    user_id: str = Depends(get_workspace_user_id),
    redis=Depends(get_redis),
) -> VoiceTranscribeResponse:
    """
    Transcribe Odia / Hindi / English (or any language) audio using Groq Whisper directly in the spoken language.
    Audio bytes are handled strictly in memory and never stored in Qdrant, Redis, or disk.
    """
    settings = get_settings()
    await enforce_rate_limit(
        request,
        user_id,
        limit=settings.voice_rate_limit_per_min,
        scope="voice",
    )

    hint = normalize_language_hint(language_hint)
    audio_bytes = await audio.read()
    try:
        await audio.close()
    except Exception:
        pass

    safe_name, clean_mime = validate_audio_upload(
        content_type=audio.content_type,
        filename=audio.filename,
        audio_bytes=audio_bytes,
        max_mb=settings.voice_max_mb,
    )

    # Cache only the JSON response keyed by SHA-256 hash of audio + hint (TTL 5 minutes).
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
    cache = RedisCache(redis)
    cache_key = f"voice:stt:{audio_hash}:{hint}"
    cached = await cache.get_json(cache_key)
    if isinstance(cached, dict) and "text" in cached:
        logger.debug("Voice cache hit for hash prefix=%s", audio_hash[:8])
        return VoiceTranscribeResponse(**cached)

    result = await process_voice_audio(
        audio_bytes=audio_bytes,
        filename=safe_name,
        mime_type=clean_mime,
        language_hint=hint,
        client_duration_sec=duration_sec,
        client_peak_level=peak_level,
    )

    await cache.set_json(cache_key, result.model_dump(), ttl_seconds=300)
    safe_lang, _ = mask_pii(result.detected_language)
    logger.debug("Voice transcription complete (lang=%s, needs_review=%s)", safe_lang, result.needs_review)
    return result
