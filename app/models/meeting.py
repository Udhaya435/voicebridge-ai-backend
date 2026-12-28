import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Meeting(Base):
    __tablename__ = "meetings"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    meeting_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="waiting", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    participants: Mapped[list["MeetingParticipant"]] = relationship(
        "MeetingParticipant",
        back_populates="meeting",
        cascade="all, delete-orphan",
    )
    configuration: Mapped["MeetingConfiguration | None"] = relationship(
        "MeetingConfiguration",
        back_populates="meeting",
        uselist=False,
        cascade="all, delete-orphan",
    )


class MeetingParticipant(Base):
    __tablename__ = "meeting_participants"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    meeting_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("meetings.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    participant_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(80), nullable=False)
    role: Mapped[str] = mapped_column(String(24), nullable=False, default="participant")
    input_language: Mapped[str] = mapped_column(String(24), nullable=False, default="ta")
    output_language: Mapped[str] = mapped_column(String(24), nullable=False, default="en")
    joined_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    left_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    connection_status: Mapped[str] = mapped_column(String(24), nullable=False, default="connected", index=True)

    meeting: Mapped["Meeting"] = relationship("Meeting", back_populates="participants")
    translation_preference: Mapped["TranslationPreference | None"] = relationship(
        "TranslationPreference",
        back_populates="participant",
        uselist=False,
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_meeting_participants_meeting_status", "meeting_id", "connection_status"),
    )


class MeetingConfiguration(Base):
    __tablename__ = "meeting_configuration"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    meeting_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("meetings.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    translation_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    audio_quality: Mapped[str] = mapped_column(String(24), nullable=False, default="standard")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )

    meeting: Mapped["Meeting"] = relationship("Meeting", back_populates="configuration")


class TranslationPreference(Base):
    __tablename__ = "translation_preferences"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    participant_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("meeting_participants.participant_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    source_language: Mapped[str] = mapped_column(String(24), nullable=False, default="ta")
    target_language: Mapped[str] = mapped_column(String(24), nullable=False, default="en")
    voice_provider: Mapped[str] = mapped_column(String(32), nullable=False, default="indic_tts")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )

    participant: Mapped["MeetingParticipant"] = relationship(
        "MeetingParticipant",
        back_populates="translation_preference",
    )

    __table_args__ = (
        UniqueConstraint("participant_id", name="uq_translation_preferences_participant_id"),
    )
