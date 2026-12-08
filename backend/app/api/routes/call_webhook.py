"""Exotel incoming call dynamic Voicebot Applet and status callback webhook routes."""

from typing import Any, Dict

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.exceptions import AppException
from app.schemas.call_schemas import ExotelDynamicUrlResponse
from app.services.settings_service import SettingsService
from app.services.telephony.base_provider import TelephonyAuthError
from app.services.telephony.call_session_service import CallSessionService
from app.services.telephony.exotel_provider import exotel_provider

router = APIRouter(prefix="/telephony/exotel", tags=["Exotel Telephony Webhooks"])


def _verify_exotel_auth(request: Request, params: Dict[str, Any]) -> None:
    try:
        exotel_provider.verify_request_auth(
            authorization_header=request.headers.get("authorization"),
            query_params=params,
        )
    except TelephonyAuthError as exc:
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="TELEPHONY_AUTH_FAILED",
        ) from exc


@router.get(
    "/voicebot",
    response_model=ExotelDynamicUrlResponse,
    summary="Exotel Voicebot Applet Dynamic WebSocket URL Resolver",
    description=(
        "Called by Exotel Voicebot Applet on incoming calls with CallSid, CallFrom/From, "
        "CallTo/To, and Direction. Registers the CallSession and returns the wss:// stream URL."
    ),
)
async def exotel_voicebot_dynamic_url(
    request: Request,
    db: Session = Depends(get_db),
) -> ExotelDynamicUrlResponse:
    params = dict(request.query_params)
    _verify_exotel_auth(request, params)

    try:
        meta = exotel_provider.parse_incoming_webhook(params)
    except ValueError as exc:
        raise AppException(
            message=str(exc),
            status_code=status.HTTP_400_BAD_REQUEST,
            code="INVALID_EXOTEL_WEBHOOK",
        ) from exc

    app_settings = SettingsService(db).get_or_create_default()
    provider_status = exotel_provider.get_status()

    call_session, _ = CallSessionService(db).register_incoming_call(
        meta,
        default_language=app_settings.language,
        sample_rate=provider_status["sample_rate"],
    )

    host = request.headers.get("host", "127.0.0.1:8000")
    is_https = request.url.scheme == "https" or (
        request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    stream_url = exotel_provider.build_stream_url(
        request_host=host,
        is_https=is_https,
        call_sid=call_session.exotel_call_sid,
    )
    return ExotelDynamicUrlResponse(url=stream_url)


async def _handle_status_callback(request: Request, db: Session) -> Dict[str, Any]:
    params: Dict[str, Any] = dict(request.query_params)
    if request.method == "POST":
        content_type = (request.headers.get("content-type") or "").lower()
        if "application/json" in content_type:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    params.update(body)
            except Exception:
                pass
        else:
            try:
                form = await request.form()
                params.update(dict(form))
            except Exception:
                pass

    _verify_exotel_auth(request, params)

    try:
        meta = exotel_provider.parse_status_callback(params)
    except ValueError as exc:
        raise AppException(
            message=str(exc),
            status_code=status.HTTP_400_BAD_REQUEST,
            code="INVALID_EXOTEL_CALLBACK",
        ) from exc

    session = CallSessionService(db).apply_status_callback(meta)
    return {
        "status": "ok",
        "call_id": str(session.id),
        "exotel_call_sid": session.exotel_call_sid,
        "call_status": session.status,
        "webhook_event_count": session.webhook_event_count,
    }


@router.post(
    "/status",
    summary="Exotel Call Status Callback Webhook (POST)",
    description="Handles Exotel call completion, missed/busy/failed updates idempotently.",
)
async def exotel_status_callback_post(
    request: Request,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return await _handle_status_callback(request, db)


@router.get(
    "/status",
    summary="Exotel Call Status Callback Webhook (GET)",
    description="Handles Exotel GET status callbacks idempotently.",
)
async def exotel_status_callback_get(
    request: Request,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return await _handle_status_callback(request, db)
