"""Abstract telephony provider contract enabling future providers beyond Exotel."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class IncomingCallMetadata:
    """Normalized incoming call metadata across telephony providers."""

    provider: str
    provider_call_id: str
    caller_number: str
    destination_number: str
    direction: str = "incoming"
    status: str = "ringing"
    duration_seconds: int = 0
    failure_reason: Optional[str] = None
    custom_parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MediaStreamEvent:
    """Normalized bidirectional WebSocket stream event."""

    event_type: str  # connected | start | media | dtmf | mark | stop | unknown
    stream_sid: Optional[str] = None
    call_sid: Optional[str] = None
    caller_number: Optional[str] = None
    destination_number: Optional[str] = None
    direction: Optional[str] = None
    sample_rate: int = 8000
    media_payload_b64: Optional[str] = None
    dtmf_digit: Optional[str] = None
    mark_name: Optional[str] = None
    stop_reason: Optional[str] = None
    custom_parameters: Dict[str, Any] = field(default_factory=dict)


class TelephonyAuthError(Exception):
    """Raised when provider webhook or WebSocket authentication fails."""

    def __init__(self, message: str = "Invalid telephony provider credentials.") -> None:
        self.message = message
        super().__init__(message)


class TelephonyProvider(ABC):
    """Provider-agnostic interface for incoming calls and bidirectional audio streaming."""

    name: str

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Return provider configuration readiness without exposing secrets."""

    @abstractmethod
    def verify_request_auth(
        self,
        *,
        authorization_header: Optional[str],
        query_params: Dict[str, Any],
    ) -> None:
        """Validate provider authentication or raise TelephonyAuthError."""

    @abstractmethod
    def parse_incoming_webhook(self, params: Dict[str, Any]) -> IncomingCallMetadata:
        """Parse provider incoming call webhook payload."""

    @abstractmethod
    def parse_status_callback(self, params: Dict[str, Any]) -> IncomingCallMetadata:
        """Parse provider call lifecycle status callback."""

    @abstractmethod
    def parse_ws_event(self, raw_message: str) -> MediaStreamEvent:
        """Parse an incoming provider WebSocket JSON message."""

    @abstractmethod
    def build_media_message(self, stream_sid: str, pcm_b64: str) -> Dict[str, Any]:
        """Build an outgoing audio media payload in provider format."""

    @abstractmethod
    def build_clear_message(self, stream_sid: str) -> Dict[str, Any]:
        """Build a barge-in buffer clear payload in provider format."""

    @abstractmethod
    def build_mark_message(self, stream_sid: str, name: str) -> Dict[str, Any]:
        """Build a playback synchronization mark payload in provider format."""

    def list_missing_fields(self) -> List[str]:
        return self.get_status().get("missing_fields", [])
