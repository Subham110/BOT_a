from pydantic import BaseModel


class VoiceTranscribeResponse(BaseModel):
    """API response returned by POST /voice/transcribe in the spoken language."""

    text: str
    detected_language: str
    needs_review: bool
