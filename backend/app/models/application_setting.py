"""Application settings SQLAlchemy model."""

from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy import Boolean, Float, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class ApplicationSetting(TimestampMixin, Base):
    """Stores persisted voice assistant configuration profiles."""

    __tablename__ = "application_settings"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    setting_key: Mapped[str] = mapped_column(
        String(80), unique=True, default="default", nullable=False, index=True
    )
    ai_model: Mapped[str] = mapped_column(
        String(80), default="qwen2.5:3b", nullable=False
    )
    temperature: Mapped[float] = mapped_column(Float, default=0.4, nullable=False)
    max_tokens: Mapped[int] = mapped_column(Integer, default=512, nullable=False)
    stt_provider: Mapped[str] = mapped_column(
        String(80), default="faster-whisper", nullable=False
    )
    tts_provider: Mapped[str] = mapped_column(
        String(80), default="piper", nullable=False
    )
    voice_profile: Mapped[str] = mapped_column(
        String(80), default="sunny_en_social", nullable=False
    )
    speech_pace: Mapped[float] = mapped_column(Float, default=0.98, nullable=False)
    language: Mapped[str] = mapped_column(String(40), default="English", nullable=False)
    memory_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    memory_window_turns: Mapped[int] = mapped_column(Integer, default=10, nullable=False)
    redis_session_ttl_mins: Mapped[int] = mapped_column(
        Integer, default=30, nullable=False
    )
    rag_top_k: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    human_transfer_enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    transfer_confidence_threshold: Mapped[float] = mapped_column(
        Float, default=0.65, nullable=False
    )
    escalation_queue: Mapped[str] = mapped_column(
        String(120), default="MyShopzzy Sales & Onboarding Team", nullable=False
    )
    escalation_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
