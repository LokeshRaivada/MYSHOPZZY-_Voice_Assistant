"""Analytics endpoint schemas."""

from typing import Dict, List, Literal
from pydantic import BaseModel, Field


class AnalyticsSummary(BaseModel):
    total_calls: int
    resolved_calls: int
    transferred_calls: int
    avg_duration_sec: float


class CallVolumePoint(BaseModel):
    label: str
    total: int
    resolved: int
    transferred: int


class DurationTrendPoint(BaseModel):
    label: str
    minutes: float


class CategoryBreakdown(BaseModel):
    name: str
    count: int
    percentage: int


class AnalyticsData(BaseModel):
    summary: AnalyticsSummary
    call_volume: List[CallVolumePoint]
    duration_trend: List[DurationTrendPoint]
    categories: List[CategoryBreakdown]
    lead_status_breakdown: Dict[str, int] = Field(default_factory=dict)
    plan_interest_breakdown: List[CategoryBreakdown] = Field(default_factory=list)
    callbacks_pending: int = 0
    demos_scheduled: int = 0


class AnalyticsResponse(BaseModel):
    """Response model for GET /api/v1/analytics."""

    status: str = "ok"
    implemented: bool = True
    timeframe: Literal["daily", "weekly"]
    data: AnalyticsData
