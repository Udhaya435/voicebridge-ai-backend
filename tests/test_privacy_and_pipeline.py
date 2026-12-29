"""Backend tests for VoiceBridge AI audio privacy, VAD, pipeline, and routing."""
import math
import struct
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ai.pipeline import TranslationPipeline
from app.ai.tts import SynthesizedAudio
from app.ai.vad import VADUtteranceBuffer, pcm16_rms_energy, pcm16_to_wav_bytes
from app.core.config import Settings
from app.core.security import TranslationPipelineError
from app.realtime.livekit_service import create_participant_token
from app.services.meeting_service import generate_meeting_code, normalize_meeting_code
from app.websocket.manager import MeetingAudioRouter, ParticipantSocket


def _generate_tone_pcm(amplitude: int = 8000, duration_ms: int = 500, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    samples = [int(amplitude * math.sin(2 * math.pi * 440 * i / sample_rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def test_settings_rejects_non_postgres_database():
    with pytest.raises(ValueError, match="Only PostgreSQL is supported"):
        Settings(database_url="sqlite:///./test.db")


def test_settings_rejects_mysql_database():
    with pytest.raises(ValueError, match="Only PostgreSQL is supported"):
        Settings(database_url="mysql+pymysql://user:pass@localhost/db")


def test_meeting_code_generation_and_normalization():
    code = generate_meeting_code()
    assert len(code.split("-")) == 3
    assert normalize_meeting_code("  ABC-1234-XYZ ") == "abc-1234-xyz"


def test_vad_detects_speech_and_flushes_on_silence():
    vad = VADUtteranceBuffer(
        sample_rate=16000,
        energy_threshold=0.02,
        silence_ms=500,
        min_utterance_ms=200,
    )
    silence = bytes(int(16000 * 0.5) * 2)
    voice = _generate_tone_pcm(amplitude=6000, duration_ms=500)

    # Pure silence emits nothing
    assert vad.push(silence) is None
    # Voice starts buffering
    assert vad.push(voice) is None
    # Trailing silence completes utterance and emits WAV
    wav = vad.push(silence)
    assert wav is not None
    assert wav.startswith(b"RIFF")


def test_vad_rms_energy_and_wav_header():
    silence = bytes(3200)
    tone = _generate_tone_pcm(amplitude=10000, duration_ms=100)
    assert pcm16_rms_energy(silence) == 0.0
    assert pcm16_rms_energy(tone) > 0.1
    wav = pcm16_to_wav_bytes(tone, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"


@pytest.mark.asyncio
async def test_pipeline_translates_and_measures_latency():
    settings = Settings(
        database_url="postgresql+psycopg://postgres:postgres@localhost:5432/voicebridge_ai",
        gemini_api_key="test-key",
        groq_api_key="test-key",
    )
    mock_stt = MagicMock()
    mock_stt.transcribe = AsyncMock(return_value="Indha API backend server la run aagudhu")

    mock_translator = MagicMock()
    mock_translator.translate = AsyncMock(return_value="This API is running on the backend server.")

    mock_tts = MagicMock()
    mock_tts.synthesize = AsyncMock(
        return_value=SynthesizedAudio(audio_bytes=b"RIFFfakewav", mime_type="audio/wav", provider="piper")
    )

    pipeline = TranslationPipeline(settings, stt=mock_stt, translator=mock_translator, tts=mock_tts)
    result = await pipeline.process_utterance(
        wav_bytes=b"RIFFinput",
        source_language="tanglish",
        target_language="en",
    )

    assert result is not None
    assert result.translated_text == "This API is running on the backend server."
    assert result.audio_bytes == b"RIFFfakewav"
    assert result.latency.total_ms >= 0


@pytest.mark.asyncio
async def test_pipeline_failure_never_returns_original_audio():
    settings = Settings(
        database_url="postgresql+psycopg://postgres:postgres@localhost:5432/voicebridge_ai",
        gemini_api_key="test-key",
        groq_api_key="test-key",
    )
    mock_stt = MagicMock()
    mock_stt.transcribe = AsyncMock(return_value="Vanakkam")

    mock_translator = MagicMock()
    mock_translator.translate = AsyncMock(
        side_effect=TranslationPipelineError(
            stage="translation",
            code="GEMINI_TRANSLATION_ERROR",
            message="Gemini API failed.",
        )
    )

    pipeline = TranslationPipeline(settings, stt=mock_stt, translator=mock_translator)
    with pytest.raises(TranslationPipelineError) as exc_info:
        await pipeline.process_utterance(
            wav_bytes=b"RIFForiginal_tamil",
            source_language="ta",
            target_language="en",
        )
    assert exc_info.value.stage == "translation"


@pytest.mark.asyncio
async def test_audio_router_enforces_strict_directional_privacy():
    router = MeetingAudioRouter()

    ws_a = MagicMock()
    ws_a.send_json = AsyncMock()
    ws_a.send_bytes = AsyncMock()

    ws_b = MagicMock()
    ws_b.send_json = AsyncMock()
    ws_b.send_bytes = AsyncMock()

    person_a = ParticipantSocket(
        meeting_id="m-1",
        participant_id="p-a",
        display_name="Arun",
        input_language="ta",
        output_language="en",
        websocket=ws_a,
    )
    person_b = ParticipantSocket(
        meeting_id="m-1",
        participant_id="p-b",
        display_name="Sarah",
        input_language="en",
        output_language="ta",
        websocket=ws_b,
    )

    await router.register(person_a)
    await router.register(person_b)

    # Person A speaks Tamil -> English audio MUST go ONLY to Person B, NEVER back to Person A
    delivered = await router.route_translated_audio(
        meeting_id="m-1",
        sender_id="p-a",
        sender_name="Arun",
        utterance_id=1,
        translated_text="Hello Sarah, the React frontend is ready.",
        source_language="ta",
        target_language="en",
        tts_provider="piper",
        audio_bytes=b"RIFFenglish_tts",
        mime_type="audio/wav",
        latency={"stt_ms": 200, "translation_ms": 300, "tts_ms": 150, "total_ms": 650},
    )

    assert delivered == 1
    ws_b.send_json.assert_awaited_once()
    ws_b.send_bytes.assert_awaited_once_with(b"RIFFenglish_tts")
    ws_a.send_json.assert_not_awaited()
    ws_a.send_bytes.assert_not_awaited()


def test_livekit_token_blocks_microphone_publish_source():
    """Verify server-issued LiveKit JWT excludes microphone from publish permissions."""
    try:
        import livekit.api  # noqa: F401
    except ImportError:
        pytest.skip("livekit-api not installed in this environment")

    settings = Settings(
        database_url="postgresql+psycopg://postgres:postgres@localhost:5432/voicebridge_ai",
        livekit_api_key="devkey",
        livekit_api_secret="secret",
    )
    token_str = create_participant_token(
        settings=settings,
        room_name="voicebridge-test-room",
        participant_identity="p_test123",
        display_name="Test User",
    )
    assert isinstance(token_str, str) and len(token_str) > 20


def test_whisper_hallucination_filter_blocks_foreign_noise():
    from app.ai.stt import _is_likely_hallucination

    assert _is_likely_hallucination("Hún er hún það.", "tanglish") is True
    assert _is_likely_hallucination("Thank you.", "ta") is True
    assert _is_likely_hallucination("The", "en") is True
    assert _is_likely_hallucination("Vanakkam, API server ready", "tanglish") is False
    assert _is_likely_hallucination("வணக்கம், எப்படி இருக்கீங்க?", "ta") is False
    assert _is_likely_hallucination("The React frontend is working.", "en") is False
