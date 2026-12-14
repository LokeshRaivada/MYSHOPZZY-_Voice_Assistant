"""Exotel AgentStream / Voicebot Applet telephony provider implementation."""

import base64
import hmac
import json
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from app.core.config import settings
from app.services.telephony.base_provider import (
    IncomingCallMetadata,
    MediaStreamEvent,
    TelephonyAuthError,
    TelephonyProvider,
)

EXOTEL_STATUS_MAP = {
    "ringing": "ringing",
    "in-progress": "in_progress",
    "in_progress": "in_progress",
    "answered": "in_progress",
    "completed": "completed",
    "busy": "missed",
    "no-answer": "missed",
    "canceled": "missed",
    "cancelled": "missed",
    "failed": "failed",
}


class ExotelProvider(TelephonyProvider):
    """Implements Exotel's Voicebot Applet HTTP dynamic endpoint, callbacks, and WS contract."""

    name = "exotel"

    def get_status(self) -> Dict[str, Any]:
        missing: List[str] = []
        if not settings.EXOTEL_ACCOUNT_SID:
            missing.append("EXOTEL_ACCOUNT_SID")
        if not settings.EXOTEL_API_KEY:
            missing.append("EXOTEL_API_KEY")
        if not settings.EXOTEL_API_TOKEN:
            missing.append("EXOTEL_API_TOKEN")
        if not settings.EXOTEL_VIRTUAL_NUMBER:
            missing.append("EXOTEL_VIRTUAL_NUMBER")

        configured = len(missing) == 0
        return {
            "provider": self.name,
            "configured": configured,
            "missing_fields": missing,
            "subdomain": settings.EXOTEL_SUBDOMAIN,
            "virtual_number": settings.EXOTEL_VIRTUAL_NUMBER,
            "sample_rate": settings.EXOTEL_SAMPLE_RATE,
        }

    def _auth_enabled(self) -> bool:
        return bool(
            settings.EXOTEL_WEBHOOK_TOKEN
            or (settings.EXOTEL_API_KEY and settings.EXOTEL_API_TOKEN)
        )

    def verify_request_auth(
        self,
        *,
        authorization_header: Optional[str],
        query_params: Dict[str, Any],
    ) -> None:
        """Verify Exotel Basic Auth or shared webhook token using constant-time comparison."""
        if not self._auth_enabled():
            # Development mode: credentials not yet configured in .env
            return

        # 1. Shared webhook token via query (?token=...) or header
        token_param = str(query_params.get("token") or "")
        if settings.EXOTEL_WEBHOOK_TOKEN and token_param:
            if hmac.compare_digest(token_param, settings.EXOTEL_WEBHOOK_TOKEN):
                return
            raise TelephonyAuthError("Invalid Exotel webhook token.")

        # 2. HTTP Basic Auth (Exotel standard: wss://<API_KEY>:<API_TOKEN>@domain/...)
        if authorization_header and authorization_header.lower().startswith("basic "):
            encoded = authorization_header.split(" ", 1)[1].strip()
            try:
                decoded = base64.b64decode(encoded).decode("utf-8")
                user_part, pass_part = decoded.split(":", 1)
            except Exception as exc:
                raise TelephonyAuthError("Malformed Basic authentication header.") from exc

            if (
                settings.EXOTEL_API_KEY
                and settings.EXOTEL_API_TOKEN
                and hmac.compare_digest(user_part, settings.EXOTEL_API_KEY)
                and hmac.compare_digest(pass_part, settings.EXOTEL_API_TOKEN)
            ):
                return
            raise TelephonyAuthError("Invalid Exotel API key or API token.")

        raise TelephonyAuthError(
            "Missing Exotel webhook or WebSocket authentication credentials."
        )

    def build_stream_url(
        self,
        *,
        request_host: str,
        is_https: bool,
        call_sid: str,
    ) -> str:
        """Build the wss:// URL returned by Exotel Voicebot Applet's dynamic HTTP endpoint."""
        if settings.EXOTEL_PUBLIC_BASE_URL:
            base = settings.EXOTEL_PUBLIC_BASE_URL.rstrip("/")
            if base.startswith("https://"):
                ws_base = "wss://" + base[len("https://") :]
            elif base.startswith("http://"):
                ws_base = "ws://" + base[len("http://") :]
            else:
                ws_base = f"wss://{base}"
        else:
            scheme = "wss" if is_https else "ws"
            ws_base = f"{scheme}://{request_host}"

        # Embed Basic Auth if Exotel credentials are configured (per Exotel Streaming docs),
        # or pass shared webhook token as query parameter.
        if settings.EXOTEL_API_KEY and settings.EXOTEL_API_TOKEN:
            proto, rest = ws_base.split("://", 1)
            ws_base = (
                f"{proto}://{settings.EXOTEL_API_KEY}:{settings.EXOTEL_API_TOKEN}@{rest}"
            )

        query_dict: Dict[str, Any] = {
            "sample-rate": settings.EXOTEL_SAMPLE_RATE,
            "call_sid": call_sid,
        }
        if settings.EXOTEL_WEBHOOK_TOKEN and not (
            settings.EXOTEL_API_KEY and settings.EXOTEL_API_TOKEN
        ):
            query_dict["token"] = settings.EXOTEL_WEBHOOK_TOKEN

        return f"{ws_base}/ws/exotel/media?{urlencode(query_dict)}"

    def parse_incoming_webhook(self, params: Dict[str, Any]) -> IncomingCallMetadata:
        call_sid = str(params.get("CallSid") or params.get("call_sid") or "").strip()
        if not call_sid:
            raise ValueError("Missing required Exotel CallSid parameter.")

        caller = str(
            params.get("CallFrom") or params.get("From") or params.get("from") or "Unknown"
        ).strip()
        destination = str(
            params.get("CallTo")
            or params.get("To")
            or params.get("to")
            or settings.EXOTEL_VIRTUAL_NUMBER
            or "MYSHOPZZY-EXOPHONE"
        ).strip()
        raw_dir = str(params.get("Direction") or "incoming").strip().lower()
        if raw_dir in ("incoming", "inbound"):
            direction = "incoming"
        elif raw_dir in ("outgoing", "outbound"):
            direction = "outbound"
        else:
            raise ValueError("Unsupported call direction. Expected incoming or outbound.")

        reserved_keys = {
            "CallSid",
            "call_sid",
            "CallFrom",
            "From",
            "from",
            "CallTo",
            "To",
            "to",
            "Direction",
            "CurrentTime",
            "Created",
            "token",
        }
        custom_params = {k: v for k, v in params.items() if k not in reserved_keys}

        return IncomingCallMetadata(
            provider=self.name,
            provider_call_id=call_sid,
            caller_number=caller,
            destination_number=destination,
            direction=direction,
            status="ringing",
            custom_parameters=custom_params,
        )

    def parse_status_callback(self, params: Dict[str, Any]) -> IncomingCallMetadata:
        call_sid = str(params.get("CallSid") or params.get("call_sid") or "").strip()
        if not call_sid:
            raise ValueError("Missing required Exotel CallSid in status callback.")

        raw_status = str(
            params.get("Status") or params.get("CallStatus") or "completed"
        ).strip().lower()
        mapped_status = EXOTEL_STATUS_MAP.get(raw_status, "completed")

        raw_duration = (
            params.get("Duration")
            or params.get("DialCallDuration")
            or params.get("ConversationDuration")
            or 0
        )
        try:
            duration_seconds = max(0, int(float(raw_duration)))
        except (TypeError, ValueError):
            duration_seconds = 0

        caller = str(
            params.get("CallFrom") or params.get("From") or "Unknown"
        ).strip()
        destination = str(
            params.get("CallTo")
            or params.get("To")
            or settings.EXOTEL_VIRTUAL_NUMBER
            or "MYSHOPZZY-EXOPHONE"
        ).strip()

        failure_reason = params.get("Reason") or params.get("ErrorMessage")

        return IncomingCallMetadata(
            provider=self.name,
            provider_call_id=call_sid,
            caller_number=caller,
            destination_number=destination,
            direction="incoming",
            status=mapped_status,
            duration_seconds=duration_seconds,
            failure_reason=str(failure_reason) if failure_reason else None,
        )

    def parse_ws_event(self, raw_message: str) -> MediaStreamEvent:
        data = json.loads(raw_message)
        event = str(data.get("event") or "unknown").lower()
        stream_sid = data.get("stream_sid")

        if event == "start":
            start_obj = data.get("start") or {}
            media_fmt = start_obj.get("media_format") or {}
            sample_rate = int(
                media_fmt.get("sample_rate") or settings.EXOTEL_SAMPLE_RATE or 8000
            )
            return MediaStreamEvent(
                event_type="start",
                stream_sid=start_obj.get("stream_sid") or stream_sid,
                call_sid=start_obj.get("call_sid"),
                caller_number=start_obj.get("from"),
                destination_number=start_obj.get("to"),
                direction=start_obj.get("direction") or "inbound",
                sample_rate=sample_rate,
                custom_parameters=start_obj.get("custom_parameters") or {},
            )

        if event == "media":
            media_obj = data.get("media") or {}
            return MediaStreamEvent(
                event_type="media",
                stream_sid=stream_sid,
                media_payload_b64=media_obj.get("payload"),
            )

        if event == "dtmf":
            dtmf_obj = data.get("dtmf") or {}
            return MediaStreamEvent(
                event_type="dtmf",
                stream_sid=stream_sid,
                dtmf_digit=str(dtmf_obj.get("digit") or ""),
            )

        if event == "mark":
            mark_obj = data.get("mark") or {}
            return MediaStreamEvent(
                event_type="mark",
                stream_sid=stream_sid,
                mark_name=mark_obj.get("name"),
            )

        if event == "stop":
            stop_obj = data.get("stop") or {}
            return MediaStreamEvent(
                event_type="stop",
                stream_sid=stream_sid,
                call_sid=stop_obj.get("call_sid"),
                stop_reason=stop_obj.get("reason"),
            )

        return MediaStreamEvent(event_type=event, stream_sid=stream_sid)

    def build_media_message(self, stream_sid: str, pcm_b64: str) -> Dict[str, Any]:
        return {
            "event": "media",
            "stream_sid": stream_sid,
            "media": {"payload": pcm_b64},
        }

    def build_clear_message(self, stream_sid: str) -> Dict[str, Any]:
        return {
            "event": "clear",
            "stream_sid": stream_sid,
        }

    def build_mark_message(self, stream_sid: str, name: str) -> Dict[str, Any]:
        return {
            "event": "mark",
            "stream_sid": stream_sid,
            "mark": {"name": name},
        }


exotel_provider = ExotelProvider()
