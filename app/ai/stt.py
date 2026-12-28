"""Groq Whisper Speech-to-Text integration.

Uses Groq's OpenAI-compatible audio transcription API.
Current supported multilingual models:
- whisper-large-v3-turbo (default: fast, low latency)
- whisper-large-v3 (higher accuracy for Tamil/Tanglish)
"""
import asyncio
import logging
from typing import Optional

from app.core.config import Settings
from app.core.security import TranslationPipelineError

logger = logging.getLogger(__name__)

TANGLISH_PROMPT = (
    "Conversation may mix Tamil and English (Tanglish). "
    "Preserve English technical terms exactly: React, Python, JavaScript, TypeScript, "
    "API, backend, frontend, database, PostgreSQL, deployment, server, software, developer."
)

ENGLISH_PROMPT = (
    "Technical software meeting. Preserve terms: React, Python, JavaScript, TypeScript, "
    "API, backend, frontend, database, PostgreSQL, deployment, server, software, developer."
)


class GroqWhisperSTT:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None

    def _get_client(self):
        if not self.settings.is_groq_configured:
            raise TranslationPipelineError(
                stage="stt",
                code="GROQ_NOT_CONFIGURED",
                message="Groq API key is not configured on the backend. Add GROQ_API_KEY in backend/.env.",
            )
        if self._client is None:
            from groq import AsyncGroq

            self._client = AsyncGroq(api_key=self.settings.groq_api_key)
        return self._client

    async def transcribe(
        self,
        wav_bytes: bytes,
        source_language: str,
        mime_type: str = "audio/wav",
    ) -> str:
        """Transcribe speech audio bytes to text.

        Never writes audio to disk; sends bytes directly from memory.
        """
        if not wav_bytes or len(wav_bytes) < 64:
            return ""

        client = self._get_client()

        # Language mapping:
        # Explicit ISO codes for Tamil/Hindi/Telugu/Malayalam/Kannada/English.
        # For Tanglish ('tanglish'), omit forced language so Whisper handles code-switching better.
        whisper_lang: Optional[str] = None
        prompt = ENGLISH_PROMPT
        indic_codes = ("ta", "hi", "te", "ml", "kn")
        if source_language in indic_codes:
            whisper_lang = source_language
            prompt = TANGLISH_PROMPT
        elif source_language == "tanglish":
            whisper_lang = None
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

        try:
            kwargs = {
                "file": (filename, wav_bytes),
                "model": self.settings.groq_whisper_model,
                "prompt": prompt,
                "response_format": "json",
                "temperature": 0.0,
            }
            if whisper_lang:
                kwargs["language"] = whisper_lang

            result = await asyncio.wait_for(
                client.audio.transcriptions.create(**kwargs),
                timeout=self.settings.processing_timeout_seconds,
            )
            text = (getattr(result, "text", "") or "").strip()
            return text
        except asyncio.TimeoutError as exc:
            logger.warning("Groq Whisper STT timed out.")
            raise TranslationPipelineError(
                stage="stt",
                code="STT_TIMEOUT",
                message="Speech recognition timed out. Original audio was blocked for privacy.",
            ) from exc
        except TranslationPipelineError:
            raise
        except Exception as exc:
            logger.exception("Groq Whisper STT failed: %s", exc)
            raise TranslationPipelineError(
                stage="stt",
                code="GROQ_STT_ERROR",
                message="Speech recognition failed via Groq Whisper. Original audio was not transmitted.",
            ) from exc
