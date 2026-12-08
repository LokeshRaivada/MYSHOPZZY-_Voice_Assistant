"""Incoming telephone call session SQLAlchemy model."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Boolean, DateTime, Index, Integer, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.call_summary import CallSummary
    from app.models.call_transcript import CallTranscript


class CallSession(TimestampMixin, Base):
    """Persists an incoming Exotel telephone call lifecycle."""

    __tablename__ = "call_sessions"
    __table_args__ = (
        Index("ix_call_sessions_status_started", "status", "started_at"),
        Index("ix_call_sessions_caller_started", "caller_number", "started_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    provider: Mapped[str] = mapped_column(String(40), default="exotel", nullable=False)
    exotel_call_sid: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    stream_sid: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, index=True
    )
    caller_number: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    destination_number: Mapped[str] = mapped_column(
        String(40), nullable=False, index=True
    )
    direction: Mapped[str] = mapped_column(
        String(32), default="incoming", nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(40), default="ringing", nullable=False, index=True
    )
    selected_language: Mapped[str] = mapped_column(
        String(40), default="English", nullable=False
    )
    ai_state: Mapped[str] = mapped_column(
        String(40), default="idle", nullable=False
    )
    audio_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, default=8000, nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
        index=True,
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    duration_seconds: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    webhook_event_count: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    transcripts: Mapped[List[CallTranscript]] = relationship(
        "CallTranscript",
        back_populates="call_session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="CallTranscript.sequence_number",
    )
    summary: Mapped[Optional[CallSummary]] = relationship(
        "CallSummary",
        back_populates="call_session",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
