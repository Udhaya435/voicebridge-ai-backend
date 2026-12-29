from functools import lru_cache
from typing import List
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "development"
    app_name: str = "VoiceBridge AI"
    debug: bool = False
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Database: PostgreSQL ONLY
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/voicebridge_ai"

    # AI Providers
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    groq_api_key: str = ""
    groq_whisper_model: str = "whisper-large-v3-turbo"

    # LiveKit Open Source
    livekit_url: str = "ws://localhost:7880"
    livekit_api_key: str = "devkey"
    livekit_api_secret: str = "secret"

    # Text-to-Speech Providers
    english_tts_provider: str = "piper"
    piper_executable: str = "piper"
    piper_english_model_path: str = "voices/en_US-lessac-medium.onnx"

    tamil_tts_provider: str = "indic_tts"
    indic_tts_url: str = "http://localhost:5002/api/tts"
    piper_tamil_model_path: str = "voices/ta_IN-model.onnx"

    # Audio & Pipeline settings
    audio_chunk_duration_ms: int = 250
    max_audio_buffer_seconds: int = 6
    max_audio_payload_bytes: int = 524288  # 512 KB per WebSocket chunk
    vad_energy_threshold: float = 0.015
    vad_silence_ms: int = 600
    processing_timeout_seconds: float = 30.0
    stt_timeout_seconds: float = 30.0
    translation_timeout_seconds: float = 25.0
    tts_timeout_seconds: float = 45.0
    audio_queue_max_size: int = 3

    # Rate limiting
    rate_limit_per_minute: int = 60

    @field_validator("database_url")
    @classmethod
    def validate_postgres_only(cls, v: str) -> str:
        allowed_prefixes = ("postgresql://", "postgresql+psycopg://")
        if not v.startswith(allowed_prefixes):
            raise ValueError(
                "Only PostgreSQL is supported. DATABASE_URL must start with "
                "'postgresql+psycopg://' or 'postgresql://'."
            )
        return v

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and not self.gemini_api_key.startswith("your_"))

    @property
    def is_groq_configured(self) -> bool:
        return bool(self.groq_api_key and not self.groq_api_key.startswith("your_"))


@lru_cache()
def get_settings() -> Settings:
    return Settings()
