"""Settings endpoints backed by PostgreSQL."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.database import get_db
from app.schemas.settings import (
    RuntimePipelineStatusResponse,
    SettingsOut,
    SettingsResponse,
    SettingsUpdate,
)
from app.services.settings_service import SettingsService

router = APIRouter(
    prefix="/settings",
    tags=["Settings"],
    dependencies=[Depends(require_admin)],
)


@router.get(
    "/runtime-status",
    response_model=RuntimePipelineStatusResponse,
    summary="Inspect Actual Runtime AI & Voice Pipeline Telemetry",
)
async def get_runtime_status_endpoint(
    db: Session = Depends(get_db),
) -> RuntimePipelineStatusResponse:
    runtime = await SettingsService(db).get_runtime_status()
    return RuntimePipelineStatusResponse(**runtime)


@router.get(
    "",
    response_model=SettingsResponse,
    summary="Get AI Pipeline Settings",
)
async def get_settings_endpoint(db: Session = Depends(get_db)) -> SettingsResponse:
    setting = SettingsService(db).get_or_create_default()
    return SettingsResponse(
        status="ok",
        implemented=True,
        settings=SettingsOut.model_validate(setting),
    )


@router.put(
    "",
    response_model=SettingsResponse,
    summary="Update AI Pipeline Settings",
)
async def update_settings_endpoint(
    payload: SettingsUpdate,
    db: Session = Depends(get_db),
) -> SettingsResponse:
    setting = SettingsService(db).update_default(payload)
    return SettingsResponse(
        status="ok",
        implemented=True,
        settings=SettingsOut.model_validate(setting),
    )
