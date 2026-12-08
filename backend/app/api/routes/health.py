"""Health check endpoint."""

from fastapi import APIRouter

from app.schemas.health import HealthResponse
from app.services.health_service import get_health_status

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Backend & Database Health Check",
    description="Returns FastAPI service status and verifies PostgreSQL connectivity if configured.",
)
async def health_check() -> HealthResponse:
    return HealthResponse(**get_health_status())
