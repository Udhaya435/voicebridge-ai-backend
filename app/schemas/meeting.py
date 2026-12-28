import uuid
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SupportedLanguage = Literal["ta", "tanglish", "hi", "te", "ml", "kn", "en"]
INDIC_LANGUAGES = ("ta", "tanglish", "hi", "te", "ml", "kn")
AudioQuality = Literal["low", "standard", "high"]
ParticipantRole = Literal["host", "participant"]
ConnectionStatus = Literal["connected", "reconnecting", "disconnected", "left"]


class MeetingCreateRequest(BaseModel):
    translation_enabled: bool = True
    audio_quality: AudioQuality = "standard"


class MeetingConfigurationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    meeting_id: uuid.UUID
    translation_enabled: bool
    audio_quality: str
    created_at: datetime
    updated_at: datetime


class TranslationPreferenceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    participant_id: str
    source_language: str
    target_language: str
    voice_provider: str
    created_at: datetime
    updated_at: datetime


class ParticipantResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    meeting_id: uuid.UUID
    participant_id: str
    display_name: str
    role: str
    input_language: str
    output_language: str
    joined_at: datetime
    left_at: Optional[datetime] = None
    connection_status: str


class MeetingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    meeting_code: str
    status: str
    created_at: datetime
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    configuration: Optional[MeetingConfigurationResponse] = None
    active_participant_count: int = 0


class MeetingJoinRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=80)
    input_language: SupportedLanguage = "ta"
    output_language: SupportedLanguage = "en"
    role: Optional[ParticipantRole] = None

    @field_validator("display_name")
    @classmethod
    def strip_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Display name cannot be empty.")
        return cleaned

    @field_validator("output_language")
    @classmethod
    def validate_pair(cls, v: str, info):
        src = info.data.get("input_language")
        if src == v:
            raise ValueError("Input language and output language must be different.")
        if src in INDIC_LANGUAGES and v != "en":
            raise ValueError("Indic language input must translate to English ('en').")
        if src == "en" and v not in INDIC_LANGUAGES:
            raise ValueError("English input must translate to a supported Indic language.")
        return v


class MeetingJoinResponse(BaseModel):
    meeting: MeetingResponse
    participant: ParticipantResponse
    translation_preference: TranslationPreferenceResponse


class MeetingLeaveRequest(BaseModel):
    participant_id: str = Field(..., min_length=1, max_length=64)


class LiveKitTokenResponse(BaseModel):
    token: str
    url: str
    room_name: str
    participant_identity: str
    display_name: str


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    database: Literal["connected", "disconnected"]
    gemini_configured: bool
    groq_configured: bool
    english_tts_provider: str
    tamil_tts_provider: str
    livekit_url: str
    timestamp: datetime
