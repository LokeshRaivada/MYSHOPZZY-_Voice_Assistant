"""Incoming telephone call monitoring, transcript, summary, and provider status REST routes."""

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.database import get_db
from app.schemas.call_schemas import (
    CallDetailOut,
    CallSessionOut,
    CallsListResponse,
    CallStatsOut,
    CallSummaryOut,
    CallSummaryResponse,
    CallTranscriptOut,
    CallTranscriptResponse,
    TelephonyStatusResponse,
)
from app.services.telephony.call_session_service import CallSessionService
from app.services.telephony.exotel_provider import exotel_provider

router = APIRouter(
    prefix="/calls",
    tags=["Incoming Calls"],
    dependencies=[Depends(require_admin)],
)


@router.get(
    "/status",
    response_model=TelephonyStatusResponse,
    summary="Get Exotel Telephony Integration Status",
)
async def get_telephony_status() -> TelephonyStatusResponse:
    info = exotel_provider.get_status()
    instructions = []
    if not info["configured"]:
        instructions = [
            "1. Create an Exotel account (India/Mumbai or Singapore) and request Voicebot Applet activation from hello@exotel.com.",
            "2. Set EXOTEL_ACCOUNT_SID, EXOTEL_API_KEY, EXOTEL_API_TOKEN, EXOTEL_VIRTUAL_NUMBER, and EXOTEL_PUBLIC_BASE_URL in backend/.env.",
            "3. Expose FastAPI over public HTTPS/WSS and configure the Exotel Voicebot Applet URL to https://<domain>/api/v1/telephony/exotel/voicebot.",
        ]

    return TelephonyStatusResponse(
        status="ok",
        provider=info["provider"],
        configured=info["configured"],
        missing_fields=info["missing_fields"],
        subdomain=info["subdomain"],
        virtual_number=info["virtual_number"],
        sample_rate=info["sample_rate"],
        websocket_path="/ws/exotel/media",
        dynamic_endpoint_path="/api/v1/telephony/exotel/voicebot",
        status_callback_path="/api/v1/telephony/exotel/status",
        setup_instructions=instructions,
    )


@router.get(
    "",
    response_model=CallsListResponse,
    summary="List Incoming Telephone Calls",
)
async def list_incoming_calls(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    search: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> CallsListResponse:
    items, total, stats = CallSessionService(db).list_calls(
        limit=limit, offset=offset, status_filter=status_filter, search=search
    )
    provider_info = exotel_provider.get_status()
    return CallsListResponse(
        status="ok",
        provider=provider_info["provider"],
        provider_configured=provider_info["configured"],
        stats=CallStatsOut(**stats),
        items=[CallSessionOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{call_id}",
    response_model=CallDetailOut,
    summary="Get Incoming Call Details",
)
async def get_call_detail(
    call_id: UUID,
    db: Session = Depends(get_db),
) -> CallDetailOut:
    call = CallSessionService(db).get_call(call_id, include_relations=True)
    return CallDetailOut.model_validate(call)


@router.get(
    "/{call_id}/transcript",
    response_model=CallTranscriptResponse,
    summary="Get Incoming Call Transcript",
)
async def get_call_transcript(
    call_id: UUID,
    db: Session = Depends(get_db),
) -> CallTranscriptResponse:
    entries = CallSessionService(db).get_transcripts(call_id)
    return CallTranscriptResponse(
        status="ok",
        call_id=call_id,
        items=[CallTranscriptOut.model_validate(e) for e in entries],
        total=len(entries),
    )


@router.get(
    "/{call_id}/summary",
    response_model=CallSummaryResponse,
    summary="Get Incoming Call Summary",
)
async def get_call_summary(
    call_id: UUID,
    db: Session = Depends(get_db),
) -> CallSummaryResponse:
    call = CallSessionService(db).get_call(call_id, include_relations=True)
    return CallSummaryResponse(
        status="ok",
        call_id=call_id,
        summary=(
            CallSummaryOut.model_validate(call.summary)
            if call.summary is not None
            else None
        ),
    )
