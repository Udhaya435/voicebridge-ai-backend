import secrets
import string
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.core.security import (
    MeetingEndedError,
    MeetingNotFoundError,
    ParticipantValidationError,
)
from app.models.meeting import (
    Meeting,
    MeetingConfiguration,
    MeetingParticipant,
    TranslationPreference,
)
from app.schemas.meeting import (
    MeetingCreateRequest,
    MeetingJoinRequest,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def generate_meeting_code() -> str:
    """Generate a human-friendly unique meeting code like 'vbg-4k9p-2mx'."""
    alphabet = string.ascii_lowercase + string.digits
    part1 = "".join(secrets.choice(alphabet) for _ in range(3))
    part2 = "".join(secrets.choice(alphabet) for _ in range(4))
    part3 = "".join(secrets.choice(alphabet) for _ in range(3))
    return f"{part1}-{part2}-{part3}"


def normalize_meeting_code(raw: str) -> str:
    return raw.strip().lower()


def create_meeting(db: Session, payload: MeetingCreateRequest) -> Meeting:
    for _ in range(5):
        code = generate_meeting_code()
        existing = db.scalar(select(Meeting).where(Meeting.meeting_code == code))
        if not existing:
            break
    else:
        code = f"vb-{uuid.uuid4().hex[:8]}"

    meeting = Meeting(
        meeting_code=code,
        status="waiting",
    )
    db.add(meeting)
    db.flush()

    config = MeetingConfiguration(
        meeting_id=meeting.id,
        translation_enabled=payload.translation_enabled,
        audio_quality=payload.audio_quality,
    )
    db.add(config)
    db.commit()
    db.refresh(meeting)
    return meeting


def get_meeting_by_code(db: Session, meeting_code: str) -> Meeting:
    code = normalize_meeting_code(meeting_code)
    stmt = (
        select(Meeting)
        .options(
            joinedload(Meeting.configuration),
            joinedload(Meeting.participants),
        )
        .where(Meeting.meeting_code == code)
    )
    meeting = db.scalar(stmt)
    if not meeting:
        raise MeetingNotFoundError(code)
    return meeting


def get_meeting_by_id(db: Session, meeting_id: str) -> Meeting:
    try:
        uid = uuid.UUID(meeting_id)
    except ValueError:
        # Also allow lookup by meeting_code for convenience
        return get_meeting_by_code(db, meeting_id)

    stmt = (
        select(Meeting)
        .options(
            joinedload(Meeting.configuration),
            joinedload(Meeting.participants),
        )
        .where(Meeting.id == uid)
    )
    meeting = db.scalar(stmt)
    if not meeting:
        raise MeetingNotFoundError(meeting_id)
    return meeting


def count_active_participants(meeting: Meeting) -> int:
    return sum(
        1
        for p in meeting.participants
        if p.connection_status in ("connected", "reconnecting") and p.left_at is None
    )


def join_meeting(
    db: Session,
    meeting_code: str,
    payload: MeetingJoinRequest,
) -> tuple[Meeting, MeetingParticipant, TranslationPreference]:
    settings = get_settings()
    meeting = get_meeting_by_code(db, meeting_code)

    if meeting.status == "ended":
        raise MeetingEndedError(meeting.meeting_code)

    active_count = count_active_participants(meeting)
    assigned_role = payload.role or ("host" if active_count == 0 else "participant")
    participant_id = f"p_{secrets.token_hex(8)}"

    participant = MeetingParticipant(
        meeting_id=meeting.id,
        participant_id=participant_id,
        display_name=payload.display_name,
        role=assigned_role,
        input_language=payload.input_language,
        output_language=payload.output_language,
        connection_status="connected",
    )
    db.add(participant)
    db.flush()

    voice_provider = (
        settings.english_tts_provider
        if payload.output_language == "en"
        else settings.tamil_tts_provider
    )
    pref = TranslationPreference(
        participant_id=participant.participant_id,
        source_language=payload.input_language,
        target_language=payload.output_language,
        voice_provider=voice_provider,
    )
    db.add(pref)

    if meeting.status == "waiting":
        meeting.status = "active"
        meeting.started_at = _utcnow()

    db.commit()
    db.refresh(meeting)
    db.refresh(participant)
    db.refresh(pref)
    return meeting, participant, pref


def leave_meeting(db: Session, meeting_code: str, participant_id: str) -> MeetingParticipant:
    meeting = get_meeting_by_code(db, meeting_code)
    participant = db.scalar(
        select(MeetingParticipant).where(
            MeetingParticipant.meeting_id == meeting.id,
            MeetingParticipant.participant_id == participant_id,
        )
    )
    if not participant:
        raise ParticipantValidationError("Participant does not belong to this meeting.")

    participant.connection_status = "left"
    participant.left_at = _utcnow()
    db.flush()

    # Check remaining active participants
    remaining = db.scalars(
        select(MeetingParticipant).where(
            MeetingParticipant.meeting_id == meeting.id,
            MeetingParticipant.left_at.is_(None),
            MeetingParticipant.connection_status.in_(("connected", "reconnecting")),
        )
    ).all()

    if not remaining and meeting.status == "active":
        meeting.status = "waiting"

    db.commit()
    db.refresh(participant)
    return participant


def get_participants(db: Session, meeting_code: str) -> List[MeetingParticipant]:
    meeting = get_meeting_by_code(db, meeting_code)
    stmt = (
        select(MeetingParticipant)
        .where(MeetingParticipant.meeting_id == meeting.id)
        .order_by(MeetingParticipant.joined_at.asc())
    )
    return list(db.scalars(stmt).all())


def validate_participant_in_meeting(
    db: Session,
    meeting_identifier: str,
    participant_id: str,
    allow_rejoin: bool = True,
) -> tuple[Meeting, MeetingParticipant]:
    meeting = get_meeting_by_id(db, meeting_identifier)
    if meeting.status == "ended":
        raise MeetingEndedError(meeting.meeting_code)

    participant = db.scalar(
        select(MeetingParticipant).where(
            MeetingParticipant.meeting_id == meeting.id,
            MeetingParticipant.participant_id == participant_id,
        )
    )
    if not participant:
        raise ParticipantValidationError("Participant is not registered in this meeting.")

    if not allow_rejoin and participant.left_at is not None:
        raise ParticipantValidationError("Participant has already left this meeting.")

    return meeting, participant


def update_participant_connection_status(
    db: Session,
    participant_id: str,
    status: str,
) -> Optional[MeetingParticipant]:
    participant = db.scalar(
        select(MeetingParticipant).where(MeetingParticipant.participant_id == participant_id)
    )
    if not participant:
        return None
    participant.connection_status = status
    if status == "connected" and participant.left_at is not None:
        participant.left_at = None
    db.commit()
    db.refresh(participant)
    return participant
