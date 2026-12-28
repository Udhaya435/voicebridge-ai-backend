"""End-to-end async audio translation pipeline: STT -> Gemini Translation -> TTS.

Privacy guarantee:
- If ANY stage fails, raises TranslationPipelineError.
- Original microphone audio is NEVER returned or forwarded to the remote participant.
"""
import time
from dataclasses import dataclass

from app.ai.stt import GroqWhisperSTT
from app.ai.translator import GeminiTranslator
from app.ai.tts import TTSRouter
from app.core.config import Settings


@dataclass
class PipelineLatency:
    stt_ms: float
    translation_ms: float
    tts_ms: float
    total_ms: float


@dataclass
class PipelineResult:
    source_text: str
    translated_text: str
    audio_bytes: bytes
    mime_type: str
    tts_provider: str
    source_language: str
    target_language: str
    latency: PipelineLatency


class TranslationPipeline:
    def __init__(
        self,
        settings: Settings,
        stt: GroqWhisperSTT | None = None,
        translator: GeminiTranslator | None = None,
        tts: TTSRouter | None = None,
    ):
        self.settings = settings
        self.stt = stt or GroqWhisperSTT(settings)
        self.translator = translator or GeminiTranslator(settings)
        self.tts = tts or TTSRouter(settings)

    async def process_utterance(
        self,
        wav_bytes: bytes,
        source_language: str,
        target_language: str,
        mime_type: str = "audio/wav",
    ) -> PipelineResult | None:
        """Run STT -> Translation -> TTS for a single speech utterance.

        Returns None if the utterance produced no recognizable speech.
        Raises TranslationPipelineError on any provider error (never falling back to original audio).
        """
        t0 = time.perf_counter()

        # Stage 1: Speech-to-Text (Groq Whisper)
        stt_start = time.perf_counter()
        source_text = await self.stt.transcribe(
            wav_bytes=wav_bytes,
            source_language=source_language,
            mime_type=mime_type,
        )
        stt_ms = (time.perf_counter() - stt_start) * 1000.0
        if not source_text:
            return None

        # Stage 2: Translation (Google Gemini)
        tr_start = time.perf_counter()
        translated_text = await self.translator.translate(
            text=source_text,
            source_language=source_language,
            target_language=target_language,
        )
        translation_ms = (time.perf_counter() - tr_start) * 1000.0
        if not translated_text:
            return None

        # Stage 3: Text-to-Speech (Piper for English, Indic-TTS/IndicF5 for Tamil)
        tts_start = time.perf_counter()
        synth = await self.tts.synthesize(
            text=translated_text,
            target_language=target_language,
        )
        tts_ms = (time.perf_counter() - tts_start) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineResult(
            source_text=source_text,
            translated_text=translated_text,
            audio_bytes=synth.audio_bytes,
            mime_type=synth.mime_type,
            tts_provider=synth.provider,
            source_language=source_language,
            target_language=target_language,
            latency=PipelineLatency(
                stt_ms=round(stt_ms, 1),
                translation_ms=round(translation_ms, 1),
                tts_ms=round(tts_ms, 1),
                total_ms=round(total_ms, 1),
            ),
        )
