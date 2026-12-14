"""Pydantic schemas for Sarvam Instant Voice Cloning and persisted VoiceProfile records."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class VoiceProfileOut(BaseModel):
    """Serialized PostgreSQL voice_profiles row."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    voice_name: str
    provider: str
    provider_voice_id: str
    reference_language: str
    status: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class VoiceCloningStatusResponse(BaseModel):
    """Voice cloning readiness and active profile summary (no secrets)."""

    status: Literal["ok"] = "ok"
    cloning_ready: bool
    details: Dict[str, Any]
    active_profile: Optional[VoiceProfileOut] = None


class VoiceProfileListResponse(BaseModel):
    """List of saved cloned voice profiles."""

    status: Literal["ok"] = "ok"
    active_voice_id: Optional[str] = None
    total: int
    items: List[VoiceProfileOut]


class VoiceProfileCreateResponse(BaseModel):
    """Response returned after creating and storing a cloned voice."""

    status: Literal["ok"] = "ok"
    profile: VoiceProfileOut
    reference_text: Optional[str] = None
    background_noise_removed: Optional[bool] = None
    latency_ms: float


class VoiceProfileActivationRequest(BaseModel):
    """Payload to activate or deactivate a saved personal voice."""

    is_active: bool = True


class VoiceProfileActionResponse(BaseModel):
    """Response returned after updating active state on a voice profile."""

    status: Literal["ok"] = "ok"
    profile: VoiceProfileOut


class VoiceProfileDeleteResponse(BaseModel):
    """Response returned after deleting a voice profile."""

    status: Literal["ok"] = "ok"
    deleted_id: UUID
    provider_voice_id: str


class VoiceCloningTestRequest(BaseModel):
    """Payload for generating a sample speech preview from a saved cloned voice."""

    text: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="English", max_length=40)
    output_audio_codec: Literal["mp3", "wav"] = "mp3"
    pace: Optional[float] = Field(default=None, ge=0.7, le=1.6)
