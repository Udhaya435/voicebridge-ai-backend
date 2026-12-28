"""Initial VoiceBridge AI PostgreSQL schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-28 11:30:00
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "meetings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("meeting_code", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="waiting"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("meeting_code", name="uq_meetings_meeting_code"),
    )
    op.create_index("ix_meetings_meeting_code", "meetings", ["meeting_code"], unique=True)
    op.create_index("ix_meetings_status", "meetings", ["status"], unique=False)

    op.create_table(
        "meeting_participants",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "meeting_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("meetings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("participant_id", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=80), nullable=False),
        sa.Column("role", sa.String(length=24), nullable=False, server_default="participant"),
        sa.Column("input_language", sa.String(length=24), nullable=False, server_default="ta"),
        sa.Column("output_language", sa.String(length=24), nullable=False, server_default="en"),
        sa.Column("joined_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("left_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("connection_status", sa.String(length=24), nullable=False, server_default="connected"),
        sa.UniqueConstraint("participant_id", name="uq_meeting_participants_participant_id"),
    )
    op.create_index("ix_meeting_participants_meeting_id", "meeting_participants", ["meeting_id"])
    op.create_index(
        "ix_meeting_participants_participant_id",
        "meeting_participants",
        ["participant_id"],
        unique=True,
    )
    op.create_index(
        "ix_meeting_participants_connection_status",
        "meeting_participants",
        ["connection_status"],
    )
    op.create_index(
        "ix_meeting_participants_meeting_status",
        "meeting_participants",
        ["meeting_id", "connection_status"],
    )

    op.create_table(
        "meeting_configuration",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "meeting_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("meetings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("translation_enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("audio_quality", sa.String(length=24), nullable=False, server_default="standard"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.UniqueConstraint("meeting_id", name="uq_meeting_configuration_meeting_id"),
    )
    op.create_index(
        "ix_meeting_configuration_meeting_id",
        "meeting_configuration",
        ["meeting_id"],
        unique=True,
    )

    op.create_table(
        "translation_preferences",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "participant_id",
            sa.String(length=64),
            sa.ForeignKey("meeting_participants.participant_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("source_language", sa.String(length=24), nullable=False, server_default="ta"),
        sa.Column("target_language", sa.String(length=24), nullable=False, server_default="en"),
        sa.Column("voice_provider", sa.String(length=32), nullable=False, server_default="indic_tts"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.UniqueConstraint("participant_id", name="uq_translation_preferences_participant_id"),
    )
    op.create_index(
        "ix_translation_preferences_participant_id",
        "translation_preferences",
        ["participant_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_table("translation_preferences")
    op.drop_table("meeting_configuration")
    op.drop_table("meeting_participants")
    op.drop_table("meetings")
