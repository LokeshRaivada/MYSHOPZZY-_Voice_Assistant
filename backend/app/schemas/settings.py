"""Settings Pydantic schemas for PostgreSQL persistence and live runtime telemetry."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import settings as app_config

SUPPORTED_STT_PROVIDERS = {"sarvam-saaras-v4", "browser"}
SUPPORTED_TTS_PROVIDERS = {"sarvam-bulbul-v4-flash", "browser"}
SUPPORTED_LANGUAGES = {"English", "Telugu", "Hindi"}
UNSUPPORTED_CLOUD_MODELS = {
    "gpt-4o-mini",
    "gpt-4o",
    "claude-3.5-sonnet",
    "llama-3.1-70b-local",
    "qwen2.5:3b",
}


class SettingsUpdate(BaseModel):
    """Payload for updating AI Voice Assistant settings."""

    ai_model: Optional[str] = Field(default=None, max_length=80)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=50, le=8192)
    stt_provider: Optional[str] = Field(default=None, max_length=80)
    tts_provider: Optional[str] = Field(default=None, max_length=80)
    voice_profile: Optional[str] = Field(default=None, max_length=80)
    speech_pace: Optional[float] = Field(default=None, ge=0.7, le=1.6)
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
        if cleaned.lower() in UNSUPPORTED_CLOUD_MODELS or not cleaned.lower().startswith("gemini"):
            raise ValueError(
                f"LLM model '{cleaned}' is not supported. Active Gemini LLM model is '{app_config.GEMINI_MODEL}'."
            )
        return cleaned

    @field_validator("stt_provider")
    @classmethod
    def validate_stt_provider(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if cleaned in {"sarvam", "sarvam-stt", "saaras:v4"}:
            cleaned = "sarvam-saaras-v4"
        if cleaned not in SUPPORTED_STT_PROVIDERS:
            raise ValueError(
                f"Unsupported STT provider '{value}'. Supported STT: sarvam-saaras-v4, browser."
            )
        return cleaned

    @field_validator("tts_provider")
    @classmethod
    def validate_tts_provider(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if cleaned in {"sarvam", "sarvam-tts", "bulbul:v4-flash"}:
            cleaned = "sarvam-bulbul-v4-flash"
        if cleaned not in SUPPORTED_TTS_PROVIDERS:
            raise ValueError(
                f"Unsupported TTS provider '{value}'. Supported TTS: sarvam-bulbul-v4-flash, browser."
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
    speech_pace: float = 1.2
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
