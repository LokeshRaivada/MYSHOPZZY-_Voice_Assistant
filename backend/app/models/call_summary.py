"""Incoming telephone call summary SQLAlchemy model."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Boolean, ForeignKey, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.call_session import CallSession


class CallSummary(TimestampMixin, Base):
    """Stores post-call AI summary, issue, resolution, and escalation metadata."""

    __tablename__ = "call_summaries"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    call_session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("call_sessions.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    customer_issue: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    resolution_status: Mapped[str] = mapped_column(
        String(40), default="resolved", nullable=False
    )
    follow_up_required: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    escalation_status: Mapped[str] = mapped_column(
        String(40), default="none", nullable=False
    )
    lead_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    business_type: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    recommended_plan: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    call_outcome: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)

    call_session: Mapped[CallSession] = relationship(
        "CallSession", back_populates="summary"
    )
