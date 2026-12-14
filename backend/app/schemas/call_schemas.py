"""Pydantic schemas for Exotel incoming telephone calls, transcripts, and summaries."""

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CallTranscriptOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    call_session_id: UUID
    speaker: str
    message_text: str
    language: str
    sequence_number: int
    recorded_at: datetime


class CallSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    call_session_id: UUID
    customer_issue: Optional[str] = None
    summary_text: str
    resolution_status: str
    follow_up_required: bool
    escalation_status: str
    lead_status: Optional[str] = None
    business_type: Optional[str] = None
    recommended_plan: Optional[str] = None
    call_outcome: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class CallSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    provider: str
    exotel_call_sid: str
    stream_sid: Optional[str] = None
    caller_number: str
    destination_number: str
    direction: str
    status: str
    selected_language: str
    ai_state: str
    audio_active: bool
    sample_rate: int
    started_at: datetime
    ended_at: Optional[datetime] = None
    duration_seconds: int
    failure_reason: Optional[str] = None
    summary: Optional[CallSummaryOut] = None


class CallDetailOut(CallSessionOut):
    transcripts: List[CallTranscriptOut] = Field(default_factory=list)


class CallStatsOut(BaseModel):
    total_incoming_calls: int
    active_calls: int
    completed_calls: int
    missed_calls: int


class CallsListResponse(BaseModel):
    status: str = "ok"
    provider: str = "exotel"
    provider_configured: bool
    stats: CallStatsOut
    items: List[CallSessionOut] = Field(default_factory=list)
    total: int = 0
    limit: int = 20
    offset: int = 0


class CallTranscriptResponse(BaseModel):
    status: str = "ok"
    call_id: UUID
    items: List[CallTranscriptOut] = Field(default_factory=list)
    total: int = 0


class CallSummaryResponse(BaseModel):
    status: str = "ok"
    call_id: UUID
    summary: Optional[CallSummaryOut] = None


class TelephonyStatusResponse(BaseModel):
    status: str = "ok"
    provider: str = "exotel"
    configured: bool
    missing_fields: List[str] = Field(default_factory=list)
    subdomain: str
    virtual_number: Optional[str] = None
    sample_rate: int
    websocket_path: str
    dynamic_endpoint_path: str
    status_callback_path: str
    setup_instructions: List[str] = Field(default_factory=list)


class ExotelDynamicUrlResponse(BaseModel):
    url: str
