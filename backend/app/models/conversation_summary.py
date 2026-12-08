"""Conversation summary SQLAlchemy model."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Optional

from sqlalchemy import ForeignKey, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.conversation import Conversation


class ConversationSummary(TimestampMixin, Base):
    """Stores 1-to-1 structured summary metadata for a conversation."""

    __tablename__ = "conversation_summaries"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    resolution_status: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    sentiment: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    enquiry_category: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)

    conversation: Mapped[Conversation] = relationship(
        "Conversation", back_populates="summary"
    )
