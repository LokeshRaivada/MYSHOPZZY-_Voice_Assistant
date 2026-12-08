"""Add incoming telephone call tables (call_sessions, call_transcripts, call_summaries).

Revision ID: 0002_incoming_calls_schema
Revises: 0001_initial_schema
Create Date: 2026-12-05
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_incoming_calls_schema"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "call_sessions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=40), nullable=False),
        sa.Column("exotel_call_sid", sa.String(length=128), nullable=False),
        sa.Column("stream_sid", sa.String(length=128), nullable=True),
        sa.Column("caller_number", sa.String(length=40), nullable=False),
        sa.Column("destination_number", sa.String(length=40), nullable=False),
        sa.Column("direction", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("selected_language", sa.String(length=40), nullable=False),
        sa.Column("ai_state", sa.String(length=40), nullable=False),
        sa.Column("audio_active", sa.Boolean(), nullable=False),
        sa.Column("sample_rate", sa.Integer(), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Integer(), nullable=False),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("webhook_event_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_call_sessions")),
    )
    op.create_index(
        op.f("ix_call_sessions_caller_number"),
        "call_sessions",
        ["caller_number"],
        unique=False,
    )
    op.create_index(
        "ix_call_sessions_caller_started",
        "call_sessions",
        ["caller_number", "started_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_call_sessions_destination_number"),
        "call_sessions",
        ["destination_number"],
        unique=False,
    )
    op.create_index(
        op.f("ix_call_sessions_exotel_call_sid"),
        "call_sessions",
        ["exotel_call_sid"],
        unique=True,
    )
    op.create_index(
        op.f("ix_call_sessions_started_at"),
        "call_sessions",
        ["started_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_call_sessions_status"), "call_sessions", ["status"], unique=False
    )
    op.create_index(
        "ix_call_sessions_status_started",
        "call_sessions",
        ["status", "started_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_call_sessions_stream_sid"),
        "call_sessions",
        ["stream_sid"],
        unique=False,
    )

    op.create_table(
        "call_transcripts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("call_session_id", sa.Uuid(), nullable=False),
        sa.Column("speaker", sa.String(length=32), nullable=False),
        sa.Column("message_text", sa.Text(), nullable=False),
        sa.Column("language", sa.String(length=40), nullable=False),
        sa.Column("sequence_number", sa.Integer(), nullable=False),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["call_session_id"],
            ["call_sessions.id"],
            name=op.f("fk_call_transcripts_call_session_id_call_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_call_transcripts")),
    )
    op.create_index(
        op.f("ix_call_transcripts_call_session_id"),
        "call_transcripts",
        ["call_session_id"],
        unique=False,
    )
    op.create_index(
        "ix_call_transcripts_session_seq",
        "call_transcripts",
        ["call_session_id", "sequence_number"],
        unique=True,
    )
    op.create_index(
        op.f("ix_call_transcripts_speaker"),
        "call_transcripts",
        ["speaker"],
        unique=False,
    )

    op.create_table(
        "call_summaries",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("call_session_id", sa.Uuid(), nullable=False),
        sa.Column("customer_issue", sa.Text(), nullable=True),
        sa.Column("summary_text", sa.Text(), nullable=False),
        sa.Column("resolution_status", sa.String(length=40), nullable=False),
        sa.Column("follow_up_required", sa.Boolean(), nullable=False),
        sa.Column("escalation_status", sa.String(length=40), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["call_session_id"],
            ["call_sessions.id"],
            name=op.f("fk_call_summaries_call_session_id_call_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_call_summaries")),
    )
    op.create_index(
        op.f("ix_call_summaries_call_session_id"),
        "call_summaries",
        ["call_session_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_call_summaries_call_session_id"), table_name="call_summaries"
    )
    op.drop_table("call_summaries")

    op.drop_index(op.f("ix_call_transcripts_speaker"), table_name="call_transcripts")
    op.drop_index("ix_call_transcripts_session_seq", table_name="call_transcripts")
    op.drop_index(
        op.f("ix_call_transcripts_call_session_id"), table_name="call_transcripts"
    )
    op.drop_table("call_transcripts")

    op.drop_index(op.f("ix_call_sessions_stream_sid"), table_name="call_sessions")
    op.drop_index("ix_call_sessions_status_started", table_name="call_sessions")
    op.drop_index(op.f("ix_call_sessions_status"), table_name="call_sessions")
    op.drop_index(op.f("ix_call_sessions_started_at"), table_name="call_sessions")
    op.drop_index(op.f("ix_call_sessions_exotel_call_sid"), table_name="call_sessions")
    op.drop_index(
        op.f("ix_call_sessions_destination_number"), table_name="call_sessions"
    )
    op.drop_index("ix_call_sessions_caller_started", table_name="call_sessions")
    op.drop_index(op.f("ix_call_sessions_caller_number"), table_name="call_sessions")
    op.drop_table("call_sessions")
