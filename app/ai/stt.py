"""Groq Whisper Speech-to-Text integration.

Uses Groq's OpenAI-compatible audio transcription API with:
- Shared singleton AsyncGroq client (HTTP keep-alive connection reuse across calls/sockets)
- Separate STT timeout (stt_timeout_seconds) and retry on transient network errors
- Distinct error classification (timeout, rate limit, auth, invalid audio)
- Strict privacy: never writes audio to disk and never falls back to original audio
"""
import asyncio
import logging
import re
from typing import Dict, Optional

from app.core.config import Settings
from app.core.security import TranslationPipelineError

logger = logging.getLogger(__name__)

# Common Whisper hallucinations triggered on silence or mobile background noise
_HALLUCINATION_PHRASES = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "thank you for watching.",
    "please subscribe",
    "subtitles by",
    "the",
    "the.",
    "you",
    "you.",
    "bye.",
    "bye",
    "hmm",
    "uh",
    "...",
    "cava",
    "ça va",
    "subtitles by",
    "amara.org",
}

# Characters from unrelated European scripts (e.g. Icelandic þ/ð) hallucinated during auto-detect
_UNEXPECTED_FOREIGN_CHARS = re.compile(r"[þðæøåßłžšđčć]|[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]")


def _is_likely_hallucination(text: str, source_language: str) -> bool:
    cleaned = text.strip()
    if len(cleaned) < 2:
        return True
    normalized = cleaned.lower().strip(".,!?;:\"' ")
    if normalized in _HALLUCINATION_PHRASES or cleaned.lower() in _HALLUCINATION_PHRASES:
        return True
    # Drop random non-Indic / non-ASCII script hallucinations when user chose an Indic language or English
    if source_language in ("ta", "tanglish", "hi", "te", "ml", "kn", "en"):
        if _UNEXPECTED_FOREIGN_CHARS.search(cleaned):
            return True
    return False

TANGLISH_PROMPT = (
    "Conversation may mix Tamil and English (Tanglish). "
    "Preserve English technical terms exactly: React, Python, JavaScript, TypeScript, "
    "API, backend, frontend, database, PostgreSQL, deployment, server, software, developer."
)

ENGLISH_PROMPT = (
    "Technical software meeting. Preserve terms: React, Python, JavaScript, TypeScript, "
    "API, backend, frontend, database, PostgreSQL, deployment, server, software, developer."
)

# Shared AsyncGroq client cache keyed by api_key so TCP/TLS connections stay warm
_groq_clients: Dict[str, object] = {}


def _get_shared_groq_client(api_key: str, timeout: float):
    client = _groq_clients.get(api_key)
    if client is None:
        from groq import AsyncGroq

        client = AsyncGroq(
            api_key=api_key,
            timeout=timeout,
            max_retries=1,
        )
        _groq_clients[api_key] = client
    return client


class GroqWhisperSTT:
    def __init__(self, settings: Settings):
        self.settings = settings

    def _get_client(self):
        if not self.settings.is_groq_configured:
            raise TranslationPipelineError(
                stage="stt",
                code="GROQ_NOT_CONFIGURED",
                message="Groq API key is not configured on the backend. Add GROQ_API_KEY in backend/.env.",
            )
        return _get_shared_groq_client(
            api_key=self.settings.groq_api_key,
            timeout=max(self.settings.stt_timeout_seconds, self.settings.processing_timeout_seconds),
        )

    async def transcribe(
        self,
        wav_bytes: bytes,
        source_language: str,
        mime_type: str = "audio/wav",
    ) -> str:
        """Transcribe 16kHz mono WAV speech bytes to text in memory."""
        if not wav_bytes or len(wav_bytes) < 256:
            return ""

        client = self._get_client()

        whisper_lang: Optional[str] = None
        prompt = ENGLISH_PROMPT
        indic_codes = ("ta", "hi", "te", "ml", "kn")
        if source_language in indic_codes:
            whisper_lang = source_language
            prompt = TANGLISH_PROMPT
        elif source_language == "tanglish":
            # Force Tamil ('ta') instead of None so Whisper does NOT hallucinate
            # unrelated languages (e.g. Icelandic) on noisy mobile microphones.
            # English technical terms are still preserved via TANGLISH_PROMPT.
            whisper_lang = "ta"
            prompt = TANGLISH_PROMPT
        elif source_language == "en":
            whisper_lang = "en"
            prompt = ENGLISH_PROMPT
        else:
            raise TranslationPipelineError(
                stage="stt",
                code="UNSUPPORTED_LANGUAGE",
                message=f"Unsupported source language '{source_language}'.",
            )

        ext = "webm" if "webm" in mime_type else "wav"
        filename = f"chunk.{ext}"
        stt_timeout = max(self.settings.stt_timeout_seconds, self.settings.processing_timeout_seconds)

        kwargs = {
            "file": (filename, wav_bytes, "audio/wav" if ext == "wav" else "audio/webm"),
            "model": self.settings.groq_whisper_model,
            "prompt": prompt,
            "response_format": "json",
            "temperature": 0.0,
        }
        if whisper_lang:
            kwargs["language"] = whisper_lang

        try:
            result = await asyncio.wait_for(
                client.audio.transcriptions.create(**kwargs),
                timeout=stt_timeout,
            )
            text = (getattr(result, "text", "") or "").strip()
            if _is_likely_hallucination(text, source_language):
                logger.info("Filtered likely Whisper hallucination for lang=%s: %r", source_language, text)
                return ""
            return text
        except asyncio.TimeoutError as exc:
            logger.warning(
                "Groq Whisper STT timed out after %.1fs (bytes=%d, model=%s).",
                stt_timeout,
                len(wav_bytes),
                self.settings.groq_whisper_model,
            )
            raise TranslationPipelineError(
                stage="stt",
                code="STT_TIMEOUT",
                message=(
                    f"Speech recognition timed out after {int(stt_timeout)}s. "
                    "Original audio was blocked for privacy."
                ),
            ) from exc
        except TranslationPipelineError:
            raise
        except Exception as exc:
            err_text = str(exc).lower()
            status_code = getattr(exc, "status_code", None)
            logger.warning("Groq Whisper STT error (status=%s): %s", status_code, exc)

            if status_code == 429 or "rate limit" in err_text:
                raise TranslationPipelineError(
                    stage="stt",
                    code="GROQ_RATE_LIMIT",
                    message="Groq Whisper rate limit reached. Please pause a moment and speak again. Original audio blocked.",
                ) from exc
            if status_code in (401, 403) or "invalid api key" in err_text or "unauthorized" in err_text:
                raise TranslationPipelineError(
                    stage="stt",
                    code="GROQ_AUTH_ERROR",
                    message="Groq API authentication failed. Verify GROQ_API_KEY on the backend. Original audio blocked.",
                ) from exc
            if status_code == 400:
                raise TranslationPipelineError(
                    stage="stt",
                    code="GROQ_INVALID_AUDIO",
                    message="Audio chunk could not be decoded by Groq Whisper. Original audio blocked.",
                ) from exc

            raise TranslationPipelineError(
                stage="stt",
                code="GROQ_STT_ERROR",
                message="Speech recognition failed via Groq Whisper. Original audio was not transmitted.",
            ) from exc
