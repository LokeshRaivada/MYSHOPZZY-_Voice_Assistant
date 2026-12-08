"""Customer SQLAlchemy model."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Index, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.conversation import Conversation


class Customer(TimestampMixin, Base):
    """Represents a caller or support customer."""

    __tablename__ = "customers"
    __table_args__ = (
        Index("ix_customers_status_category", "customer_type", "enquiry_category"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    external_id: Mapped[Optional[str]] = mapped_column(
        String(64), unique=True, index=True, nullable=True
    )
    name: Mapped[str] = mapped_column(String(160), index=True, nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(40), index=True, nullable=True)
    email: Mapped[Optional[str]] = mapped_column(
        String(255), unique=True, index=True, nullable=True
    )
    customer_type: Mapped[str] = mapped_column(
        String(40), default="New Customer", nullable=False, index=True
    )
    enquiry_category: Mapped[Optional[str]] = mapped_column(
        String(120), index=True, nullable=True
    )
    preferred_language: Mapped[str] = mapped_column(
        String(40), default="English", nullable=False
    )
    previous_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    conversations: Mapped[List[Conversation]] = relationship(
        "Conversation",
        back_populates="customer",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
