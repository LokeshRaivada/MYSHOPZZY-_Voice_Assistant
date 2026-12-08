"""Conversation SQLAlchemy model."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.conversation_message import ConversationMessage
    from app.models.conversation_summary import ConversationSummary
    from app.models.customer import Customer


class Conversation(TimestampMixin, Base):
    """Represents a voice or support conversation session."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_customer_started", "customer_id", "started_at"),
        Index("ix_conversations_status_started", "status", "started_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    channel: Mapped[str] = mapped_column(String(60), default="web_voice", nullable=False)
    status: Mapped[str] = mapped_column(
        String(40), default="active", nullable=False, index=True
    )
    language: Mapped[str] = mapped_column(String(40), default="English", nullable=False)
    enquiry_category: Mapped[Optional[str]] = mapped_column(
        String(120), index=True, nullable=True
    )
    duration_seconds: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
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

    customer: Mapped[Customer] = relationship("Customer", back_populates="conversations")
    messages: Mapped[List[ConversationMessage]] = relationship(
        "ConversationMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ConversationMessage.sequence_number",
    )
    summary: Mapped[Optional[ConversationSummary]] = relationship(
        "ConversationSummary",
        back_populates="conversation",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
