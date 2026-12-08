"""Dashboard overview statistics schemas."""

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class LanguageUsageItem(BaseModel):
    """Language distribution aggregated from PostgreSQL conversations."""

    language: str
    count: int
    percentage: float


class RecentConversationSummary(BaseModel):
    """Recent conversation item with resolved customer metadata."""

    id: UUID
    customer_id: UUID
    customer_name: str
    channel: str
    enquiry_category: Optional[str] = None
    language: str
    status: str
    duration_seconds: int
    started_at: datetime


class DashboardMetrics(BaseModel):
    """PostgreSQL-aggregated dashboard KPIs."""

    total_calls: int
    active_conversations: int
    resolved_conversations: int
    avg_call_duration_seconds: float
    ai_resolution_rate: float
    total_customers: int = 0
    total_registered_users: int = 0
    total_conversations: int = 0
    completed_conversations: int = 0
    knowledge_documents: int = 0
    knowledge_chunks: int = 0
    language_usage: List[LanguageUsageItem] = Field(default_factory=list)
    recent_conversations: List[RecentConversationSummary] = Field(default_factory=list)


class DashboardStatsResponse(BaseModel):
    """Response model for GET /api/v1/dashboard/stats."""

    status: str = "ok"
    implemented: bool = True
    stats: DashboardMetrics
