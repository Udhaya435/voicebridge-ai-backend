"""Google Gemini Translation integration using the official google-genai SDK.

Translates Tamil/Tanglish <-> natural English while preserving technical terms.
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

        try:
            from google.genai import types

            tr_timeout = max(
                self.settings.translation_timeout_seconds,
                self.settings.processing_timeout_seconds,
            )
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
            translated = (response.text or "").strip()
            return translated
        except asyncio.TimeoutError as exc:
            logger.warning("Gemini translation timed out.")
            raise TranslationPipelineError(
                stage="translation",
                code="TRANSLATION_TIMEOUT",
                message="Translation timed out. Original audio was blocked for privacy.",
            ) from exc
        except TranslationPipelineError:
            raise
        except Exception as exc:
            logger.exception("Gemini translation failed: %s", exc)
            raise TranslationPipelineError(
                stage="translation",
                code="GEMINI_TRANSLATION_ERROR",
                message="Translation failed via Google Gemini API. Original audio was not transmitted.",
            ) from exc
