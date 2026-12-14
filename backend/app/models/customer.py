"""Customer SQLAlchemy model."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Boolean, Index, String, Text, Uuid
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

    # MyShopzzy Sales CRM & Lead Qualification Fields
    business_name: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    business_type: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    city: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    selling_channels: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    product_count: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    lead_status: Mapped[str] = mapped_column(
        String(20), default="Warm", server_default="Warm", nullable=False, index=True
    )
    business_requirements: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    interested_plan: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    recommended_plan: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    follow_up_status: Mapped[str] = mapped_column(
        String(40), default="Pending", server_default="Pending", nullable=False
    )
    callback_requested: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false", nullable=False
    )
    callback_preferred_time: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    call_outcome: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    additional_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    conversations: Mapped[List[Conversation]] = relationship(
        "Conversation",
        back_populates="customer",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
