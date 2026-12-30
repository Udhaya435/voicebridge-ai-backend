"""Google Gemini Translation integration using the official google-genai SDK.

Translates Tamil/Tanglish/Hindi/Telugu/Malayalam/Kannada <-> natural English
while preserving technical terms. Includes:
- Shared singleton client for HTTP keep-alive connection reuse
- 1 automatic retry with short backoff on transient 429/5xx/network errors
- Clear error classification (rate limit, auth, overloaded, timeout)
- Safe handling of empty/blocked response.text
"""
import asyncio
import logging

from app.core.config import Settings
from app.core.security import TranslationPipelineError

logger = logging.getLogger(__name__)

TECHNICAL_TERMS = (
    "React, Python, JavaScript, TypeScript, API, backend, frontend, database, "
    "PostgreSQL, deployment, server, software, developer"
)

LANGUAGE_NAMES = {
    "ta": "Tamil",
    "tanglish": "Tanglish (code-switched Tamil + English)",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "en": "English",
}


def _build_system_prompt(source_language: str, target_language: str) -> str:
    src_name = LANGUAGE_NAMES.get(source_language, source_language)
    tgt_name = LANGUAGE_NAMES.get(target_language, target_language)

    if source_language in ("ta", "tanglish", "hi", "te", "ml", "kn") and target_language == "en":
        return f"""You are a real-time simultaneous voice translator in a live software engineering meeting.
Translate the speaker's {src_name} utterance into natural, clear, conversational English.

Rules:
- Preserve exact meaning, tone, and intent.
- Keep technical software terms unchanged in English where appropriate: {TECHNICAL_TERMS}.
- Output ONLY the translated English sentence(s). No quotes, no explanations, no labels.
- If the input is already clear English, return it cleanly.
- If the input is empty or pure noise, return an empty string.
"""

    if source_language == "en" and target_language in ("ta", "tanglish", "hi", "te", "ml", "kn"):
        return f"""You are a real-time simultaneous voice translator in a live software engineering meeting.
Translate the speaker's English utterance into natural, clear, spoken {tgt_name} (using native script suitable for TTS).

Rules:
- Preserve exact meaning, tone, and intent in conversational spoken {tgt_name}.
- Keep technical software terms in English where natural for developers (e.g. {TECHNICAL_TERMS}).
- Output ONLY the translated {tgt_name} sentence(s). No quotes, no explanations, no transliteration notes.
- If the input is empty or pure noise, return an empty string.
"""

    raise TranslationPipelineError(
        stage="translation",
        code="UNSUPPORTED_LANGUAGE_PAIR",
        message=f"Unsupported translation pair: {source_language} -> {target_language}.",
    )


# Shared Gemini client cache keyed by api_key for HTTP connection reuse
_gemini_clients: dict[str, object] = {}


def _is_transient_gemini_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "503",
            "resource_exhausted",
            "unavailable",
            "overloaded",
            "temporarily",
            "connection reset",
            "read timeout",
        )
    )


class GeminiTranslator:
    def __init__(self, settings: Settings):
        self.settings = settings

    def _get_client(self):
        if not self.settings.is_gemini_configured:
            raise TranslationPipelineError(
                stage="translation",
                code="GEMINI_NOT_CONFIGURED",
                message="Gemini API key is not configured on the backend. Add GEMINI_API_KEY in backend/.env.",
            )
        client = _gemini_clients.get(self.settings.gemini_api_key)
        if client is None:
            from google import genai

            client = genai.Client(api_key=self.settings.gemini_api_key)
            _gemini_clients[self.settings.gemini_api_key] = client
        return client

    async def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
    ) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""

        client = self._get_client()
        system_instruction = _build_system_prompt(source_language, target_language)

        from google.genai import types

        tr_timeout = max(
            self.settings.translation_timeout_seconds,
            self.settings.processing_timeout_seconds,
        )

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=self.settings.gemini_model,
                        contents=cleaned,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.2,
                            max_output_tokens=256,
                        ),
                    ),
                    timeout=tr_timeout,
                )
                try:
                    return (response.text or "").strip()
                except Exception:
                    return ""
            except asyncio.TimeoutError as exc:
                last_exc = exc
                logger.warning("Gemini translation timed out on attempt %d.", attempt + 1)
                if attempt == 0:
                    await asyncio.sleep(0.4)
                    continue
                raise TranslationPipelineError(
                    stage="translation",
                    code="TRANSLATION_TIMEOUT",
                    message="Translation timed out. Original audio was blocked for privacy.",
                ) from exc
            except TranslationPipelineError:
                raise
            except Exception as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                logger.warning(
                    "Gemini translation error (attempt=%d, code=%s): %s",
                    attempt + 1,
                    status_code,
                    exc,
                )
                if attempt == 0 and _is_transient_gemini_error(exc):
                    await asyncio.sleep(0.8)
                    continue

                err_lower = str(exc).lower()
                if status_code == 429 or "resource_exhausted" in err_lower or "quota" in err_lower:
                    raise TranslationPipelineError(
                        stage="translation",
                        code="GEMINI_RATE_LIMIT",
                        message="Gemini API free-tier rate limit reached. Pause a few seconds and speak again.",
                    ) from exc
                if status_code in (401, 403) or "api_key_invalid" in err_lower or "permission" in err_lower:
                    raise TranslationPipelineError(
                        stage="translation",
                        code="GEMINI_AUTH_ERROR",
                        message="Gemini API key was rejected. Check GEMINI_API_KEY in Render Environment.",
                    ) from exc
                if status_code == 404 or "not_found" in err_lower:
                    raise TranslationPipelineError(
                        stage="translation",
                        code="GEMINI_MODEL_NOT_FOUND",
                        message=(
                            f"Gemini model '{self.settings.gemini_model}' is unavailable. "
                            "Set GEMINI_MODEL=gemini-3.5-flash-lite in Render Environment."
                        ),
                    ) from exc
                if status_code == 503 or "unavailable" in err_lower or "overloaded" in err_lower:
                    raise TranslationPipelineError(
                        stage="translation",
                        code="GEMINI_OVERLOADED",
                        message="Gemini service is temporarily busy. Please repeat that sentence.",
                    ) from exc

                # Clear diagnostic code instead of opaque generic message
                short_reason = str(exc).splitlines()[0][:120]
                raise TranslationPipelineError(
                    stage="translation",
                    code="GEMINI_TRANSLATION_ERROR",
                    message=f"Gemini translation error ({short_reason}). Original audio was not transmitted.",
                ) from exc

        raise TranslationPipelineError(
            stage="translation",
            code="GEMINI_TRANSLATION_ERROR",
            message=f"Translation failed via Google Gemini API ({last_exc}). Original audio was not transmitted.",
        )
