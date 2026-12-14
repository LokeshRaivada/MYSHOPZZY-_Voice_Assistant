"""SQLAlchemy model for personal Sarvam cloned voice profiles."""

from __future__ import annotations

import uuid

from sqlalchemy import Boolean, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class VoiceProfile(TimestampMixin, Base):
    """Stores metadata and provider voice_id for personal cloned voices."""

    __tablename__ = "voice_profiles"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    voice_name: Mapped[str] = mapped_column(String(100), nullable=False)
    provider: Mapped[str] = mapped_column(
        String(60), default="sarvam_voice_cloning", nullable=False
    )
    provider_voice_id: Mapped[str] = mapped_column(
        String(120), unique=True, nullable=False, index=True
    )
    reference_language: Mapped[str] = mapped_column(
        String(40), default="English", nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(40), default="ready", nullable=False
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
