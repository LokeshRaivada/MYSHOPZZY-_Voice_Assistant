"""Analytics endpoints backed by PostgreSQL."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.database import get_db
from app.schemas.analytics import AnalyticsResponse
from app.services.analytics_service import AnalyticsService

router = APIRouter(
    prefix="/analytics",
    tags=["Analytics"],
    dependencies=[Depends(require_admin)],
)


@router.get(
    "",
    response_model=AnalyticsResponse,
    summary="Get Analytics Metrics",
)
async def get_analytics(
    timeframe: Literal["daily", "weekly"] = Query(
        default="daily",
        description="Analytics aggregation window: 'daily' or 'weekly'.",
    ),
    db: Session = Depends(get_db),
) -> AnalyticsResponse:
    data = AnalyticsService(db).get_analytics(timeframe)
    return AnalyticsResponse(
        status="ok",
        implemented=True,
        timeframe=timeframe,
        data=data,
    )
