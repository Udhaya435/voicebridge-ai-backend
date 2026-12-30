"""Text-to-Speech providers for English (Piper) and Tamil (AI4Bharat Indic-TTS / IndicF5).

Returns actual playable WAV audio bytes. NEVER uses browser SpeechSynthesis or falls back to original audio.
"""
import asyncio
import logging
import os
import shutil
from dataclasses import dataclass

import httpx

from app.core.config import Settings
from app.core.security import TranslationPipelineError

logger = logging.getLogger(__name__)


@dataclass
class SynthesizedAudio:
    audio_bytes: bytes
    mime_type: str = "audio/wav"
    provider: str = "piper"


class PiperTTSEngine:
    """Local open-source neural TTS using Piper executable and an ONNX voice model."""

    def __init__(self, executable: str, model_path: str, timeout: float = 15.0):
        self.executable = executable
        self.model_path = model_path
        self.timeout = timeout

    def _validate(self) -> str:
        exe = shutil.which(self.executable)
        if not exe and not os.path.isfile(self.executable):
            raise TranslationPipelineError(
                stage="tts",
                code="PIPER_NOT_INSTALLED",
                message=(
                    f"Piper TTS executable '{self.executable}' was not found. "
                    "Install piper-tts or configure PIPER_EXECUTABLE in backend/.env."
                ),
            )
        if not os.path.isfile(self.model_path):
            raise TranslationPipelineError(
                stage="tts",
                code="PIPER_MODEL_MISSING",
                message=(
                    f"Piper voice model '{self.model_path}' was not found. "
                    "Download the .onnx model and set PIPER_ENGLISH_MODEL_PATH in backend/.env."
                ),
            )
        return exe or self.executable

    async def synthesize(self, text: str) -> SynthesizedAudio:
        exe = self._validate()
        try:
            proc = await asyncio.create_subprocess_exec(
                exe,
                "--model",
                self.model_path,
                "--output-raw",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=text.encode("utf-8")),
                timeout=self.timeout,
            )
            if proc.returncode != 0 or not stdout:
                err_msg = stderr.decode("utf-8", errors="replace").strip()
                logger.error("Piper TTS failed (%s): %s", proc.returncode, err_msg)
                raise TranslationPipelineError(
                    stage="tts",
                    code="PIPER_SYNTHESIS_ERROR",
                    message="English TTS generation failed via Piper. Original audio was blocked.",
                )

            # Wrap raw 16-bit mono 22050Hz PCM from Piper into WAV
            from app.ai.vad import pcm16_to_wav_bytes

            wav_bytes = pcm16_to_wav_bytes(stdout, sample_rate=22050, channels=1, sample_width=2)
            return SynthesizedAudio(audio_bytes=wav_bytes, mime_type="audio/wav", provider="piper")
        except asyncio.TimeoutError as exc:
            raise TranslationPipelineError(
                stage="tts",
                code="TTS_TIMEOUT",
                message="English TTS synthesis timed out. Original audio was blocked.",
            ) from exc
        except TranslationPipelineError:
            raise
        except Exception as exc:
            logger.exception("Unexpected Piper TTS error: %s", exc)
            raise TranslationPipelineError(
                stage="tts",
                code="PIPER_ERROR",
                message="English TTS error. Original audio was not transmitted.",
            ) from exc


_shared_httpx_client: httpx.AsyncClient | None = None


def _get_shared_httpx_client(timeout: float) -> httpx.AsyncClient:
    global _shared_httpx_client
    if _shared_httpx_client is None or _shared_httpx_client.is_closed:
        _shared_httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _shared_httpx_client


class IndicTTSEngine:
    """AI4Bharat Indic-TTS / IndicF5 / Modal HTTP service adapter with pooled keep-alive HTTP."""

    def __init__(self, endpoint_url: str, timeout: float = 45.0):
        self.endpoint_url = endpoint_url
        self.timeout = timeout

    async def synthesize(self, text: str, language: str = "ta") -> SynthesizedAudio:
        if not self.endpoint_url:
            raise TranslationPipelineError(
                stage="tts",
                code="INDIC_TTS_NOT_CONFIGURED",
                message=(
                    "Indic TTS endpoint is not configured. Start your TTS service "
                    "and set INDIC_TTS_URL in backend/.env."
                ),
            )
        try:
            client = _get_shared_httpx_client(self.timeout)
            response = await client.post(
                self.endpoint_url,
                json={"text": text, "language": language},
                timeout=self.timeout,
            )
            if response.status_code != 200 or not response.content:
                raise TranslationPipelineError(
                    stage="tts",
                    code="INDIC_TTS_HTTP_ERROR",
                    message=(
                        f"Tamil TTS service returned status {response.status_code}. "
                        "Original audio was blocked for privacy."
                    ),
                )
            content_type = response.headers.get("content-type", "audio/wav").split(";")[0]
            return SynthesizedAudio(
                audio_bytes=response.content,
                mime_type=content_type,
                provider="indic_tts",
            )
        except httpx.RequestError as exc:
            logger.warning("Could not reach Indic-TTS service at %s: %s", self.endpoint_url, exc)
            raise TranslationPipelineError(
                stage="tts",
                code="INDIC_TTS_UNREACHABLE",
                message=(
                    f"Tamil TTS service at {self.endpoint_url} is unreachable. "
                    "Ensure the AI4Bharat Indic-TTS service is running. Original audio was blocked."
                ),
            ) from exc
        except TranslationPipelineError:
            raise
        except Exception as exc:
            logger.exception("Unexpected Indic-TTS error: %s", exc)
            raise TranslationPipelineError(
                stage="tts",
                code="INDIC_TTS_ERROR",
                message="Tamil TTS synthesis failed. Original audio was not transmitted.",
            ) from exc


class TTSRouter:
    """Routes text synthesis to the configured English or Tamil open-source TTS engine."""

    def __init__(self, settings: Settings):
        self.settings = settings
        tts_timeout = max(settings.tts_timeout_seconds, settings.processing_timeout_seconds)
        self.english_piper = PiperTTSEngine(
            executable=settings.piper_executable,
            model_path=settings.piper_english_model_path,
            timeout=tts_timeout,
        )
        self.tamil_indic = IndicTTSEngine(
            endpoint_url=settings.indic_tts_url,
            timeout=tts_timeout,
        )
        self.tamil_piper = PiperTTSEngine(
            executable=settings.piper_executable,
            model_path=settings.piper_tamil_model_path,
            timeout=tts_timeout,
        )

    async def synthesize(self, text: str, target_language: str) -> SynthesizedAudio:
        cleaned = text.strip()
        if not cleaned:
            raise TranslationPipelineError(
                stage="tts",
                code="EMPTY_TTS_TEXT",
                message="No translated text available for speech synthesis.",
            )

        if target_language == "en":
            provider = self.settings.english_tts_provider.lower()
            if provider in ("indic_tts", "modal_tts"):
                return await self.tamil_indic.synthesize(cleaned, language="en")
            if provider == "piper":
                # Prefer fast remote Modal/HTTP TTS automatically if configured on low-CPU cloud hosts
                if (
                    self.settings.indic_tts_url
                    and self.settings.indic_tts_url.startswith("https://")
                    and "modal.run" in self.settings.indic_tts_url
                ):
                    try:
                        return await self.tamil_indic.synthesize(cleaned, language="en")
                    except TranslationPipelineError as exc:
                        logger.warning("Modal English TTS failed (%s), falling back to Piper.", exc.code)
                return await self.english_piper.synthesize(cleaned)
            raise TranslationPipelineError(
                stage="tts",
                code="UNSUPPORTED_TTS_PROVIDER",
                message=f"Unsupported English TTS provider '{provider}'.",
            )

        if target_language in ("ta", "tanglish", "hi", "te", "ml", "kn"):
            provider = self.settings.tamil_tts_provider.lower()
            tts_lang = "ta" if target_language == "tanglish" else target_language
            if provider == "indic_tts":
                return await self.tamil_indic.synthesize(cleaned, language=tts_lang)
            if provider == "piper":
                return await self.tamil_piper.synthesize(cleaned)
            raise TranslationPipelineError(
                stage="tts",
                code="UNSUPPORTED_TTS_PROVIDER",
                message=f"Unsupported Indic TTS provider '{provider}'.",
            )

        raise TranslationPipelineError(
            stage="tts",
            code="UNSUPPORTED_LANGUAGE",
            message=f"Unsupported target language '{target_language}'.",
        )
