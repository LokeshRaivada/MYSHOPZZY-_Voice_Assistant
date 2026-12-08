"""Analytics endpoint schemas."""

from typing import List, Literal
from pydantic import BaseModel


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


class AnalyticsResponse(BaseModel):
    """Response model for GET /api/v1/analytics."""

    status: str = "ok"
    implemented: bool = True
    timeframe: Literal["daily", "weekly"]
    data: AnalyticsData
