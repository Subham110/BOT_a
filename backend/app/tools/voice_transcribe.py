import asyncio
import logging
import math
import re
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from groq import APIConnectionError, APIStatusError, APITimeoutError, AsyncGroq, RateLimitError

from app.agents.guardrails import mask_pii
from app.agents.llm import ensure_groq_configured
from app.core.config import get_settings
from app.schemas.voice import VoiceTranscribeResponse

logger = logging.getLogger(__name__)

_ALLOWED_EXTENSIONS = {"webm", "mp4", "wav", "mp3", "ogg", "m4a"}
_ALLOWED_MIME_MAP = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/mp4": "mp4",
    "video/mp4": "mp4",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
}

_LANGUAGE_NAME_TO_CODE = {
    "en": "en",
    "english": "en",
    "hi": "hi",
    "hindi": "hi",
    "or": "or",
    "ori": "or",
    "odia": "or",
    "oriya": "or",
    "bn": "bn",
    "bengali": "bn",
    "bangla": "bn",
}

_TRANSIENT_GROQ_ERRORS = (
    asyncio.TimeoutError,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
)

# Common Whisper / whisper-large-v3-turbo hallucinations on silence or low-gain mic noise
_WHISPER_HALLUCINATION_PHRASES = {
    "thank you",
    "thank you very much",
    "thanks",
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "thank you for listening",
    "bye",
    "bye bye",
    "goodbye",
    "you",
    "subtitles by",
    "amara org",
}


def _normalize_phrase(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", (text or "").strip().lower()).strip()


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, _TRANSIENT_GROQ_ERRORS):
        return True
    if isinstance(exc, APIStatusError) and getattr(exc, "status_code", 0) >= 500:
        return True
    err = str(exc).lower()
    return any(k in err for k in ("timeout", "timed out", "rate limit", "429", "502", "503", "504", "connection"))


def validate_audio_upload(
    *,
    content_type: str | None,
    filename: str | None,
    audio_bytes: bytes,
    max_mb: int,
) -> tuple[str, str]:
    """Validate audio format and byte limits purely in memory. Returns (safe_filename, clean_mime)."""
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio recording is empty. Please speak clearly and try again.",
        )

    max_bytes = max(1, max_mb) * 1024 * 1024
    if len(audio_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Audio exceeds the {max_mb} MB limit. Please record a shorter message.",
        )

    clean_mime = (content_type or "").split(";")[0].strip().lower()
    ext = Path(filename or "").suffix.lstrip(".").lower()

    if clean_mime in _ALLOWED_MIME_MAP:
        resolved_ext = ext if ext in _ALLOWED_EXTENSIONS else _ALLOWED_MIME_MAP[clean_mime]
    elif clean_mime in {"", "application/octet-stream"} and ext in _ALLOWED_EXTENSIONS:
        resolved_ext = ext
        clean_mime = f"audio/{ext}"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported audio format. Please record using webm, mp4, wav, mp3, ogg, or m4a.",
        )

    safe_name = f"voice_clip.{resolved_ext}"
    return safe_name, clean_mime or f"audio/{resolved_ext}"


def normalize_language_code(raw_language: str | None) -> str:
    cleaned = (raw_language or "").strip().lower()
    if not cleaned:
        return "unknown"
    return _LANGUAGE_NAME_TO_CODE.get(cleaned, cleaned)


def normalize_language_hint(language_hint: str | None) -> str:
    cleaned = (language_hint or "auto").strip().lower()
    if cleaned in {"auto", "hi", "or", "en"}:
        return cleaned
    mapped = normalize_language_code(cleaned)
    return mapped if mapped in {"hi", "or", "en"} else "auto"


def _extract_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def evaluate_whisper_segments(
    *,
    segments: list[Any] | None,
    detected_language: str,
    language_hint: str,
    original_text: str,
    confidence_threshold: float,
    client_peak_level: float | None = None,
) -> tuple[bool, bool, dict[str, Any]]:
    """
    Evaluate (needs_review, is_silent, safe_metrics) from Whisper verbose_json segments.
    Confidence is mapped from segment avg_logprob using exp(avg_logprob) in (0, 1].
    """
    stripped = (original_text or "").strip()
    if not stripped:
        return True, True, {"avg_conf": 0.0, "max_no_speech": 1.0, "reject_reason": "empty_text"}

    segs = list(segments or [])
    max_no_speech = 0.0
    no_speech_probs: list[float] = []
    if segs:
        no_speech_probs = [
            float(_extract_attr_or_key(s, "no_speech_prob", 0.0) or 0.0)
            for s in segs
        ]
        max_no_speech = max(no_speech_probs)
        logprobs = [
            float(_extract_attr_or_key(s, "avg_logprob", 0.0))
            for s in segs
            if _extract_attr_or_key(s, "avg_logprob") is not None
        ]
        if logprobs:
            avg_conf = sum(math.exp(max(-10.0, min(0.0, lp))) for lp in logprobs) / len(logprobs)
        else:
            avg_conf = 0.75
    else:
        avg_conf = 0.75

    low_confidence = avg_conf < confidence_threshold
    metrics: dict[str, Any] = {
        "avg_conf": round(avg_conf, 3),
        "max_no_speech": round(max_no_speech, 3),
        "reject_reason": "",
    }

    # Only reject via no_speech_prob when truly silent (>= 0.85) or low-confidence noise (>= 0.72 & low conf)
    # so short valid Odia/Hindi phrases with VAD scores in 0.60-0.84 are preserved.
    if no_speech_probs and (
        (all(p >= 0.85 for p in no_speech_probs) and len(stripped) < 25)
        or (all(p >= 0.72 for p in no_speech_probs) and low_confidence and len(stripped) < 20)
    ):
        metrics["reject_reason"] = "high_no_speech"
        return True, True, metrics

    norm_phrase = _normalize_phrase(stripped)
    if norm_phrase in _WHISPER_HALLUCINATION_PHRASES:
        wrong_lang_for_hint = language_hint in {"hi", "or"} and detected_language == "en"
        quiet_client = client_peak_level is not None and client_peak_level < 0.015
        clearly_audible_en = (
            language_hint in {"auto", "en"}
            and client_peak_level is not None
            and client_peak_level >= 0.04
            and avg_conf >= 0.65
        )
        no_speech_cutoff = 0.60 if clearly_audible_en else 0.35
        if wrong_lang_for_hint or max_no_speech >= no_speech_cutoff or low_confidence or quiet_client:
            metrics["reject_reason"] = "hallucination_phrase"
            return True, True, metrics

    is_odia = detected_language == "or" or language_hint == "or"
    very_short = len(stripped) < 6 or (detected_language != "en" and len(stripped.split()) < 2)

    needs_review = bool(low_confidence or is_odia or very_short)
    return needs_review, False, metrics


def analyze_whisper_segments(
    *,
    segments: list[Any] | None,
    detected_language: str,
    language_hint: str,
    original_text: str,
    confidence_threshold: float,
    client_peak_level: float | None = None,
) -> tuple[bool, bool]:
    """Evaluate (needs_review, is_silent) from Whisper verbose_json segments and language signals."""
    needs_review, is_silent, _ = evaluate_whisper_segments(
        segments=segments,
        detected_language=detected_language,
        language_hint=language_hint,
        original_text=original_text,
        confidence_threshold=confidence_threshold,
        client_peak_level=client_peak_level,
    )
    return needs_review, is_silent


async def _with_one_retry(coro_factory, *, timeout_sec: float = 20.0):
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return await asyncio.wait_for(coro_factory(), timeout=timeout_sec)
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and _is_transient_error(exc):
                await asyncio.sleep(0.4)
                continue
            raise
    assert last_exc is not None
    raise last_exc


async def transcribe_audio_with_groq(
    *,
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    language_hint: str,
) -> tuple[str, str, float | None, list[Any]]:
    """Run Groq Whisper verbose_json speech-to-text strictly in memory."""
    settings = get_settings()
    api_key = ensure_groq_configured()
    client = AsyncGroq(api_key=api_key, timeout=20.0)

    kwargs: dict[str, Any] = {
        "file": (filename, audio_bytes, mime_type),
        "model": settings.groq_model_stt,
        "response_format": "verbose_json",
    }
    # Pass language='hi' for Hindi and 'en' for English; never force a code for Odia or Auto
    if language_hint == "hi":
        kwargs["language"] = "hi"
    elif language_hint == "en":
        kwargs["language"] = "en"

    try:
        resp = await _with_one_retry(
            lambda: client.audio.transcriptions.create(**kwargs),
            timeout_sec=20.0,
        )
    except HTTPException:
        raise
    except Exception as exc:
        safe_err, _ = mask_pii(str(exc))
        logger.warning("Groq STT failed: %s", safe_err[:240])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Voice transcription service is temporarily unavailable. Please try again.",
        ) from exc

    text = str(_extract_attr_or_key(resp, "text", "") or "").strip()
    raw_lang = _extract_attr_or_key(resp, "language", None)
    detected = normalize_language_code(str(raw_lang) if raw_lang is not None else None)
    if language_hint == "or" and detected in {"bn", "unknown", "or"}:
        detected = "or"
    elif detected == "unknown" and language_hint in {"hi", "en"}:
        detected = language_hint

    raw_dur = _extract_attr_or_key(resp, "duration", None)
    duration = float(raw_dur) if raw_dur is not None else None
    segments = list(_extract_attr_or_key(resp, "segments", []) or [])
    return text, detected, duration, segments


async def process_voice_audio(
    *,
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    language_hint: str,
    client_duration_sec: float | None = None,
    client_peak_level: float | None = None,
) -> VoiceTranscribeResponse:
    """Direct STT voice pipeline: validate duration/silence -> Whisper STT in spoken language (no translation)."""
    settings = get_settings()
    if client_duration_sec is not None and client_duration_sec > settings.voice_max_seconds + 1.5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Audio exceeds the {settings.voice_max_seconds}-second duration limit.",
        )

    transcript_text, detected_lang, whisper_duration, segments = await transcribe_audio_with_groq(
        audio_bytes=audio_bytes,
        filename=filename,
        mime_type=mime_type,
        language_hint=language_hint,
    )

    if whisper_duration is not None and whisper_duration > settings.voice_max_seconds + 1.5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Audio exceeds the {settings.voice_max_seconds}-second duration limit.",
        )

    needs_review, is_silent, metrics = evaluate_whisper_segments(
        segments=segments,
        detected_language=detected_lang,
        language_hint=language_hint,
        original_text=transcript_text,
        confidence_threshold=settings.voice_confidence_threshold,
        client_peak_level=client_peak_level,
    )
    logger.info(
        "Voice STT metrics: bytes=%d hint=%s detected=%s text_len=%d whisper_dur=%s avg_conf=%.3f max_no_speech=%.3f peak_level=%s reject_reason=%s",
        len(audio_bytes),
        language_hint,
        detected_lang,
        len(transcript_text.strip()),
        whisper_duration,
        metrics["avg_conf"],
        metrics["max_no_speech"],
        client_peak_level,
        metrics["reject_reason"] or "none",
    )
    if is_silent:
        if metrics["reject_reason"] == "hallucination_phrase" and language_hint == "or":
            err_detail = (
                "Could not recognize clear Odia speech (Whisper heard only background sound). "
                "Try speaking closer to your microphone, selecting another mic, or using Auto."
            )
        else:
            err_detail = (
                "No clear speech was heard (your microphone may be muted, quiet, or picking up only "
                "background noise). Please check your mic and speak clearly."
            )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err_detail,
        )

    return VoiceTranscribeResponse(
        text=transcript_text,
        detected_language=detected_lang,
        needs_review=needs_review,
    )
