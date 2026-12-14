"""Conversation Pydantic schemas for PostgreSQL CRUD operations."""

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ConversationMessageCreate(BaseModel):
    """Payload to append a turn message to a conversation."""

    speaker: str = Field(..., min_length=1, max_length=40)
    content: str = Field(..., min_length=1)
    sequence_number: Optional[int] = Field(default=None, ge=1)


class ConversationMessageOut(BaseModel):
    """Serialized conversation message."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    speaker: str
    content: str
    sequence_number: int
    recorded_at: datetime
    created_at: datetime


class ConversationSummaryUpsert(BaseModel):
    """Payload to create or update a 1-to-1 conversation summary."""

    summary_text: str = Field(..., min_length=1)
    resolution_status: Optional[str] = Field(default=None, max_length=40)
    sentiment: Optional[str] = Field(default=None, max_length=40)
    enquiry_category: Optional[str] = Field(default=None, max_length=120)
    lead_status: Optional[str] = Field(default=None, max_length=20)
    business_type: Optional[str] = Field(default=None, max_length=120)
    recommended_plan: Optional[str] = Field(default=None, max_length=60)
    call_outcome: Optional[str] = Field(default=None, max_length=80)
    callback_requested: bool = False
    callback_preferred_time: Optional[str] = Field(default=None, max_length=120)


class ConversationSummaryOut(BaseModel):
    """Serialized conversation summary."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    summary_text: str
    resolution_status: Optional[str] = None
    sentiment: Optional[str] = None
    enquiry_category: Optional[str] = None
    lead_status: Optional[str] = None
    business_type: Optional[str] = None
    recommended_plan: Optional[str] = None
    call_outcome: Optional[str] = None
    callback_requested: bool = False
    callback_preferred_time: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConversationCreate(BaseModel):
    """Payload for starting or logging a conversation."""

    customer_id: UUID
    channel: str = Field(default="web_voice", max_length=60)
    status: str = Field(default="active", max_length=40)
    language: str = Field(default="English", max_length=40)
    enquiry_category: Optional[str] = Field(default=None, max_length=120)
    duration_seconds: int = Field(default=0, ge=0)


class ConversationUpdate(BaseModel):
    """Payload for updating conversation metadata."""

    status: Optional[str] = Field(default=None, max_length=40)
    language: Optional[str] = Field(default=None, max_length=40)
    enquiry_category: Optional[str] = Field(default=None, max_length=120)
    duration_seconds: Optional[int] = Field(default=None, ge=0)
    ended_at: Optional[datetime] = None


class ConversationOut(BaseModel):
    """Serialized conversation list item."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    customer_id: UUID
    channel: str
    status: str
    language: str
    enquiry_category: Optional[str] = None
    duration_seconds: int
    started_at: datetime
    ended_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class ConversationDetailOut(ConversationOut):
    """Conversation with messages and summary."""

    messages: List[ConversationMessageOut] = Field(default_factory=list)
    summary: Optional[ConversationSummaryOut] = None


class ConversationsResponse(BaseModel):
    """Paginated response model for conversation list endpoints."""

    status: str = "ok"
    implemented: bool = True
    items: List[ConversationOut] = Field(default_factory=list)
    total: int = 0
    limit: int = 20
    offset: int = 0
