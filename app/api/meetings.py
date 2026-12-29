from typing import List

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import SlidingWindowRateLimiter
from app.database.session import get_db
from app.realtime.livekit_service import create_participant_token
from app.schemas.meeting import (
    LiveKitTokenResponse,
    MeetingCreateRequest,
    MeetingJoinRequest,
    MeetingJoinResponse,
    MeetingLeaveRequest,
    MeetingResponse,
    ParticipantResponse,
    TranslationPreferenceResponse,
)
from app.services.meeting_service import (
    count_active_participants,
    create_meeting,
    get_meeting_by_code,
    get_participants,
    join_meeting,
    leave_meeting,
    validate_participant_in_meeting,
)

router = APIRouter(prefix="/api/meetings", tags=["meetings"])
settings = get_settings()
rate_limiter = SlidingWindowRateLimiter(requests_per_minute=settings.rate_limit_per_minute)


def _to_meeting_response(meeting) -> MeetingResponse:
    return MeetingResponse(
        id=meeting.id,
        meeting_code=meeting.meeting_code,
        status=meeting.status,
        created_at=meeting.created_at,
        started_at=meeting.started_at,
        ended_at=meeting.ended_at,
        configuration=meeting.configuration,
        active_participant_count=count_active_participants(meeting),
    )


@router.post("", response_model=MeetingResponse, status_code=status.HTTP_201_CREATED)
def api_create_meeting(
    request: Request,
    payload: MeetingCreateRequest | None = None,
    db: Session = Depends(get_db),
) -> MeetingResponse:
    rate_limiter.check(request)
    meeting = create_meeting(db, payload or MeetingCreateRequest())
    return _to_meeting_response(meeting)


@router.get("/{meeting_code}", response_model=MeetingResponse)
def api_get_meeting(
    meeting_code: str,
    db: Session = Depends(get_db),
) -> MeetingResponse:
    meeting = get_meeting_by_code(db, meeting_code)
    return _to_meeting_response(meeting)


@router.post("/{meeting_code}/join", response_model=MeetingJoinResponse)
def api_join_meeting(
    meeting_code: str,
    request: Request,
    payload: MeetingJoinRequest,
    db: Session = Depends(get_db),
) -> MeetingJoinResponse:
    rate_limiter.check(request)
    meeting, participant, pref = join_meeting(db, meeting_code, payload)
    return MeetingJoinResponse(
        meeting=_to_meeting_response(meeting),
        participant=ParticipantResponse.model_validate(participant),
        translation_preference=TranslationPreferenceResponse.model_validate(pref),
    )


@router.post("/{meeting_code}/leave", response_model=ParticipantResponse)
def api_leave_meeting(
    meeting_code: str,
    payload: MeetingLeaveRequest,
    db: Session = Depends(get_db),
) -> ParticipantResponse:
    participant = leave_meeting(db, meeting_code, payload.participant_id)
    return ParticipantResponse.model_validate(participant)


@router.get("/{meeting_code}/participants", response_model=List[ParticipantResponse])
def api_get_participants(
    meeting_code: str,
    db: Session = Depends(get_db),
) -> List[ParticipantResponse]:
    participants = get_participants(db, meeting_code)
    return [ParticipantResponse.model_validate(p) for p in participants]


from pydantic import BaseModel, Field
from app.ai.translator import GeminiTranslator


class TranscriptItem(BaseModel):
    speaker: str = Field(..., max_length=80)
    text: str = Field(..., min_length=1, max_length=1500)


class MeetingSummaryRequest(BaseModel):
    transcript: List[TranscriptItem] = Field(..., min_length=1, max_length=200)


class MeetingSummaryResponse(BaseModel):
    meeting_code: str
    summary: str


@router.post("/{meeting_code}/summarize", response_model=MeetingSummaryResponse)
async def api_summarize_meeting(
    meeting_code: str,
    payload: MeetingSummaryRequest,
    db: Session = Depends(get_db),
) -> MeetingSummaryResponse:
    """Generate a concise AI meeting summary + action items from client-provided transcript.

    Privacy: Transcripts are processed in memory only and NEVER persisted in PostgreSQL.
    """
    meeting = get_meeting_by_code(db, meeting_code)
    current_settings = get_settings()
    translator = GeminiTranslator(current_settings)
    client = translator._get_client()

    lines = "\n".join(f"- {item.speaker}: {item.text}" for item in payload.transcript)
    prompt = (
        "Summarize this live bilingual (Tamil/Tanglish & English) meeting concisely in English.\n"
        "Include:\n"
        "1. Key Discussion Points (bullet list)\n"
        "2. Decisions & Action Items (bullet list)\n"
        "Keep it brief, accurate, and preserve technical terms.\n\n"
        f"Transcript:\n{lines}"
    )

    from google.genai import types

    response = await client.aio.models.generate_content(
        model=current_settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=512),
    )
    summary_text = (response.text or "No summary generated.").strip()
    return MeetingSummaryResponse(meeting_code=meeting.meeting_code, summary=summary_text)


@router.get("/{meeting_code}/livekit-token", response_model=LiveKitTokenResponse)
def api_get_livekit_token(
    meeting_code: str,
    participant_id: str = Query(..., min_length=1, max_length=64),
    db: Session = Depends(get_db),
) -> LiveKitTokenResponse:
    meeting, participant = validate_participant_in_meeting(
        db=db,
        meeting_identifier=meeting_code,
        participant_id=participant_id,
        allow_rejoin=True,
    )
    room_name = f"voicebridge-{meeting.meeting_code}"
    translation_enabled = (
        meeting.configuration.translation_enabled
        if meeting.configuration is not None
        else True
    )
    token = create_participant_token(
        settings=get_settings(),
        room_name=room_name,
        participant_identity=participant.participant_id,
        display_name=participant.display_name,
        allow_microphone=not translation_enabled,
    )
    return LiveKitTokenResponse(
        token=token,
        url=get_settings().livekit_url,
        room_name=room_name,
        participant_identity=participant.participant_id,
        display_name=participant.display_name,
    )
