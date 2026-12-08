"""Settings Pydantic schemas for PostgreSQL persistence and live runtime telemetry."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import settings as app_config

SUPPORTED_STT_PROVIDERS = {"faster-whisper"}
SUPPORTED_TTS_PROVIDERS = {"piper", "browser"}
SUPPORTED_LANGUAGES = {"English", "Telugu", "Hindi"}
UNSUPPORTED_CLOUD_MODELS = {
    "gpt-4o-mini",
    "gpt-4o",
    "claude-3.5-sonnet",
    "llama-3.1-70b-local",
}


class SettingsUpdate(BaseModel):
    """Payload for updating AI Voice Assistant settings."""

    ai_model: Optional[str] = Field(default=None, max_length=80)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=50, le=8192)
    stt_provider: Optional[str] = Field(default=None, max_length=80)
    tts_provider: Optional[str] = Field(default=None, max_length=80)
    voice_profile: Optional[str] = Field(default=None, max_length=80)
    language: Optional[str] = Field(default=None, max_length=40)
    memory_enabled: Optional[bool] = None
    memory_window_turns: Optional[int] = Field(default=None, ge=1, le=50)
    redis_session_ttl_mins: Optional[int] = Field(default=None, ge=1, le=1440)
    rag_top_k: Optional[int] = Field(default=None, ge=1, le=20)
    human_transfer_enabled: Optional[bool] = None
    transfer_confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    escalation_queue: Optional[str] = Field(default=None, max_length=120)
    escalation_message: Optional[str] = None

    @field_validator("ai_model")
    @classmethod
    def validate_ai_model(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if cleaned.lower() in UNSUPPORTED_CLOUD_MODELS:
            raise ValueError(
                f"LLM model '{cleaned}' is not supported. Active local LLM model is '{app_config.OLLAMA_MODEL}'."
            )
        if cleaned.lower().startswith("gemini") and app_config.LLM_PROVIDER.lower() != "gemini":
            raise ValueError(
                f"Cloud Gemini models are disabled while LLM_PROVIDER is '{app_config.LLM_PROVIDER}'."
            )
        return cleaned

    @field_validator("stt_provider")
    @classmethod
    def validate_stt_provider(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if cleaned == "faster-whisper-local":
            cleaned = "faster-whisper"
        if cleaned not in SUPPORTED_STT_PROVIDERS:
            raise ValueError(
                f"Unsupported STT provider '{value}'. Supported local STT: faster-whisper."
            )
        return cleaned

    @field_validator("tts_provider")
    @classmethod
    def validate_tts_provider(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if cleaned not in SUPPORTED_TTS_PROVIDERS:
            raise ValueError(
                f"Unsupported TTS provider '{value}'. Supported local TTS: piper, browser."
            )
        return cleaned

    @field_validator("language")
    @classmethod
    def validate_language_field(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if cleaned not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language '{cleaned}'. Supported languages: English, Telugu, Hindi."
            )
        return cleaned


class SettingsOut(BaseModel):
    """Serialized ApplicationSetting row."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    setting_key: str
    ai_model: str
    temperature: float
    max_tokens: int
    stt_provider: str
    tts_provider: str
    voice_profile: str
    language: str
    memory_enabled: bool
    memory_window_turns: int
    redis_session_ttl_mins: int
    rag_top_k: int
    human_transfer_enabled: bool
    transfer_confidence_threshold: float
    escalation_queue: str
    escalation_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class SettingsResponse(BaseModel):
    """Response model for GET and PUT /api/v1/settings."""

    status: str = "ok"
    implemented: bool = True
    settings: SettingsOut


class RuntimePipelineStatusResponse(BaseModel):
    """Live runtime status and verified provider telemetry for Admin Settings."""

    status: Literal["ok"] = "ok"
    llm: Dict[str, Any]
    stt: Dict[str, Any]
    tts: Dict[str, Any]
    rag: Dict[str, Any]
    database: Dict[str, Any]
    memory: Dict[str, Any]
    voice_transport: Dict[str, Any]
    telephony: Dict[str, Any]
