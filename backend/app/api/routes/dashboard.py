"""Dashboard overview statistics endpoints backed by PostgreSQL."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.database import get_db
from app.schemas.dashboard import DashboardStatsResponse
from app.services.analytics_service import AnalyticsService

router = APIRouter(
    prefix="/dashboard",
    tags=["Dashboard"],
    dependencies=[Depends(require_admin)],
)


@router.get(
    "/stats",
    response_model=DashboardStatsResponse,
    summary="Get Dashboard Overview Statistics",
)
async def get_dashboard_stats(
    db: Session = Depends(get_db),
) -> DashboardStatsResponse:
    metrics = AnalyticsService(db).get_dashboard_stats()
    return DashboardStatsResponse(
        status="ok",
        implemented=True,
        stats=metrics,
    )
