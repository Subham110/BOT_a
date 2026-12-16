from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.voice import router as voice_router
from app.core.exceptions import register_exception_handlers
from app.tools.voice_transcribe import analyze_whisper_segments, validate_audio_upload


class _VoiceFakeRedis:
    def __init__(self) -> None:
        self._kv: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    async def get(self, key: str):
        return self._kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self._kv[key] = value
        return True

    async def incr(self, key: str) -> int:
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key]

    async def expire(self, key: str, ttl: int):
        return True


def _make_voice_test_app() -> FastAPI:
    test_app = FastAPI()
    register_exception_handlers(test_app)
    test_app.include_router(voice_router)
    test_app.state.redis = _VoiceFakeRedis()
    return test_app


def test_needs_review_logic():
    # High-confidence Hindi sentence -> needs_review False
    needs, silent = analyze_whisper_segments(
        segments=[{"avg_logprob": -0.15, "no_speech_prob": 0.05}],
        detected_language="hi",
        language_hint="hi",
        original_text="मेरा लोन ब्याज दर क्या है?",
        confidence_threshold=0.55,
    )
    assert needs is False
    assert silent is False

    # Low confidence -> needs_review True
    needs_low, silent_low = analyze_whisper_segments(
        segments=[{"avg_logprob": -1.4, "no_speech_prob": 0.1}],
        detected_language="hi",
        language_hint="auto",
        original_text="यह अनुबंध क्या कहता है?",
        confidence_threshold=0.55,
    )
    assert needs_low is True
    assert silent_low is False

    # Odia always flagged with needs_review=True
    needs_odia, _ = analyze_whisper_segments(
        segments=[{"avg_logprob": -0.1, "no_speech_prob": 0.02}],
        detected_language="or",
        language_hint="or",
        original_text="ମୋର ଲୋନ୍ ସୁଧ ହାର କେତେ?",
        confidence_threshold=0.55,
    )
    assert needs_odia is True

    # Very short transcript -> needs_review=True
    needs_short, _ = analyze_whisper_segments(
        segments=[{"avg_logprob": -0.1, "no_speech_prob": 0.05}],
        detected_language="en",
        language_hint="en",
        original_text="Hi",
        confidence_threshold=0.55,
    )
    assert needs_short is True

    # Silent clip -> is_silent=True
    _, is_silent = analyze_whisper_segments(
        segments=[{"avg_logprob": -0.9, "no_speech_prob": 0.94}],
        detected_language="en",
        language_hint="auto",
        original_text="...",
        confidence_threshold=0.55,
    )
    assert is_silent is True


def test_validate_audio_upload_limits():
    name, mime = validate_audio_upload(
        content_type="audio/webm;codecs=opus",
        filename="clip.webm",
        audio_bytes=b"1234",
        max_mb=10,
    )
    assert name == "voice_clip.webm"
    assert mime == "audio/webm"


def test_voice_transcribe_hindi_returns_direct_hindi_and_caches():
    test_app = _make_voice_test_app()

    whisper_resp = SimpleNamespace(
        text="इस समझौते की अंतिम तारीख 15 मई है और जुर्माना 5000 रुपये है।",
        language="hindi",
        duration=4.2,
        segments=[{"avg_logprob": -0.12, "no_speech_prob": 0.02}],
    )
    create_mock = AsyncMock(return_value=whisper_resp)
    fake_groq_client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create_mock))
    )

    uploads_before = set(Path("./uploads").glob("*")) if Path("./uploads").exists() else set()

    with (
        patch("app.tools.voice_transcribe.ensure_groq_configured", return_value="gsk-test-key"),
        patch("app.tools.voice_transcribe.AsyncGroq", return_value=fake_groq_client),
    ):
        with TestClient(test_app) as client:
            resp1 = client.post(
                "/voice/transcribe",
                files={"audio": ("hindi.webm", b"fake-webm-bytes-hindi", "audio/webm;codecs=opus")},
                data={"language_hint": "hi", "duration_sec": "4.2"},
            )
            assert resp1.status_code == 200
            body1 = resp1.json()
            assert body1["detected_language"] == "hi"
            assert "15 मई" in body1["text"]
            assert body1["needs_review"] is False
            assert create_mock.await_count == 1
            assert create_mock.call_args.kwargs["language"] == "hi"

            # Repeat audio hits Redis hash cache (no raw audio stored; zero extra Groq calls)
            resp2 = client.post(
                "/voice/transcribe",
                files={"audio": ("hindi.webm", b"fake-webm-bytes-hindi", "audio/webm;codecs=opus")},
                data={"language_hint": "hi", "duration_sec": "4.2"},
            )
            assert resp2.status_code == 200
            assert resp2.json() == body1
            assert create_mock.await_count == 1

    # Verify zero audio stored on disk and zero raw audio bytes in Redis cache
    uploads_after = set(Path("./uploads").glob("*")) if Path("./uploads").exists() else set()
    assert uploads_after == uploads_before
    assert all("fake-webm-bytes" not in v for v in test_app.state.redis._kv.values())


def test_voice_transcribe_english_returns_direct_text():
    test_app = _make_voice_test_app()

    whisper_resp = SimpleNamespace(
        text="What is the debt service coverage ratio in Q4?",
        language="english",
        duration=3.1,
        segments=[{"avg_logprob": -0.1, "no_speech_prob": 0.01}],
    )
    create_mock = AsyncMock(return_value=whisper_resp)
    fake_groq_client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create_mock))
    )

    with (
        patch("app.tools.voice_transcribe.ensure_groq_configured", return_value="gsk-test-key"),
        patch("app.tools.voice_transcribe.AsyncGroq", return_value=fake_groq_client),
    ):
        with TestClient(test_app) as client:
            resp = client.post(
                "/voice/transcribe",
                files={"audio": ("english.webm", b"fake-webm-bytes-en", "audio/webm")},
                data={"language_hint": "auto"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["detected_language"] == "en"
            assert body["text"] == "What is the debt service coverage ratio in Q4?"
            assert body["needs_review"] is False


def test_voice_transcribe_odia_returns_direct_odia_and_flags_needs_review():
    test_app = _make_voice_test_app()

    whisper_resp = SimpleNamespace(
        text="ମୋର ବ୍ୟାଙ୍କ ଲୋନ୍ ବିଷୟରେ କୁହନ୍ତୁ।",
        language="bengali",
        duration=3.5,
        segments=[{"avg_logprob": -0.25, "no_speech_prob": 0.04}],
    )
    create_mock = AsyncMock(return_value=whisper_resp)
    fake_groq_client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create_mock))
    )

    with (
        patch("app.tools.voice_transcribe.ensure_groq_configured", return_value="gsk-test-key"),
        patch("app.tools.voice_transcribe.AsyncGroq", return_value=fake_groq_client),
    ):
        with TestClient(test_app) as client:
            resp = client.post(
                "/voice/transcribe",
                files={"audio": ("odia.mp4", b"fake-mp4-bytes-odia", "audio/mp4")},
                data={"language_hint": "or"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["detected_language"] == "or"
            assert body["needs_review"] is True
            assert body["text"] == "ମୋର ବ୍ୟାଙ୍କ ଲୋନ୍ ବିଷୟରେ କୁହନ୍ତୁ।"
            assert "language" not in create_mock.call_args.kwargs


def test_voice_transcribe_rejects_empty_oversize_silent_and_overduration():
    test_app = _make_voice_test_app()

    with TestClient(test_app) as client:
        r_empty = client.post(
            "/voice/transcribe",
            files={"audio": ("empty.webm", b"", "audio/webm")},
        )
        assert r_empty.status_code == 400
        assert "empty" in r_empty.json()["error"]["message"].lower()

        r_big = client.post(
            "/voice/transcribe",
            files={"audio": ("big.webm", b"x" * (10 * 1024 * 1024 + 5), "audio/webm")},
        )
        assert r_big.status_code == 413

        r_dur = client.post(
            "/voice/transcribe",
            files={"audio": ("long.webm", b"short-bytes", "audio/webm")},
            data={"duration_sec": "65"},
        )
        assert r_dur.status_code == 400
        assert "60" in r_dur.json()["error"]["message"]

        # Silent Whisper clip -> 400 friendly error
        silent_resp = SimpleNamespace(
            text="   ",
            language="english",
            duration=2.0,
            segments=[{"avg_logprob": -1.2, "no_speech_prob": 0.96}],
        )
        create_mock = AsyncMock(return_value=silent_resp)
        fake_groq_client = SimpleNamespace(
            audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create_mock))
        )
        with (
            patch("app.tools.voice_transcribe.ensure_groq_configured", return_value="gsk-test-key"),
            patch("app.tools.voice_transcribe.AsyncGroq", return_value=fake_groq_client),
        ):
            r_silent = client.post(
                "/voice/transcribe",
                files={"audio": ("silent.webm", b"silent-bytes", "audio/webm")},
            )
            assert r_silent.status_code == 400
            assert "speech" in r_silent.json()["error"]["message"].lower()


def test_voice_transcribe_rejects_thank_you_hallucination_and_allows_clear_english():
    test_app = _make_voice_test_app()

    # Case 1: User picked Odia ('or'), Whisper hallucinated 'Thank you.' in English -> rejected 400
    hallucinated_resp = SimpleNamespace(
        text=" Thank you.",
        language="English",
        duration=2.1,
        segments=[{"avg_logprob": -0.29, "no_speech_prob": 0.0}],
    )
    fake_client_1 = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=AsyncMock(return_value=hallucinated_resp)))
    )

    with (
        patch("app.tools.voice_transcribe.ensure_groq_configured", return_value="gsk-test-key"),
        patch("app.tools.voice_transcribe.AsyncGroq", return_value=fake_client_1),
    ):
        with TestClient(test_app) as client:
            r_odia_halluc = client.post(
                "/voice/transcribe",
                files={"audio": ("quiet.webm", b"quiet-bytes-1", "audio/webm")},
                data={"language_hint": "or"},
            )
            assert r_odia_halluc.status_code == 400
            assert "speech" in r_odia_halluc.json()["error"]["message"].lower()

            # Case 2: Auto mode with low peak_level + 'Thank you.' -> rejected 400
            r_auto_quiet = client.post(
                "/voice/transcribe",
                files={"audio": ("quiet.webm", b"quiet-bytes-2", "audio/webm")},
                data={"language_hint": "auto", "peak_level": "0.002"},
            )
            assert r_auto_quiet.status_code == 400

            # Case 3: Genuine clear English 'Thank you.' with English hint + audible peak_level -> allowed
            r_real_en = client.post(
                "/voice/transcribe",
                files={"audio": ("clear_en.webm", b"audible-bytes-en", "audio/webm")},
                data={"language_hint": "en", "peak_level": "0.25"},
            )
            assert r_real_en.status_code == 200
            assert r_real_en.json()["text"] == "Thank you."


def test_short_odia_with_moderate_no_speech_prob_is_preserved():
    needs, silent = analyze_whisper_segments(
        segments=[{"avg_logprob": -0.30, "no_speech_prob": 0.72}],
        detected_language="or",
        language_hint="or",
        original_text="ମୋର ଲୋନ୍ କେତେ?",
        confidence_threshold=0.55,
    )
    assert silent is False
    assert needs is True


def test_audible_auto_english_thank_you_is_preserved_while_quiet_is_rejected():
    needs_loud, silent_loud = analyze_whisper_segments(
        segments=[{"avg_logprob": -0.25, "no_speech_prob": 0.42}],
        detected_language="en",
        language_hint="auto",
        original_text="Thank you.",
        confidence_threshold=0.55,
        client_peak_level=0.20,
    )
    assert silent_loud is False
    assert needs_loud is False

    _, silent_quiet = analyze_whisper_segments(
        segments=[{"avg_logprob": -0.45, "no_speech_prob": 0.52}],
        detected_language="en",
        language_hint="auto",
        original_text="Thank you.",
        confidence_threshold=0.55,
        client_peak_level=0.0068,
    )
    assert silent_quiet is True
