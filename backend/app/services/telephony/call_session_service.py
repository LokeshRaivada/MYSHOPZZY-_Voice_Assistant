"""Incoming call session management, idempotent webhook updates, and transcripts."""

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from uuid import UUID

from fastapi import status
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.call_session import CallSession
from app.models.call_summary import CallSummary
from app.models.call_transcript import CallTranscript
from app.repositories.call_repository import CallRepository
from app.services.telephony.base_provider import IncomingCallMetadata


class CallSessionService:
    """Manages CallSession, CallTranscript, and CallSummary persistence."""

    def __init__(self, db: Session) -> None:
        self.repo = CallRepository(db)

    def register_incoming_call(
        self,
        meta: IncomingCallMetadata,
        *,
        default_language: str = "English",
        sample_rate: int = 8000,
    ) -> Tuple[CallSession, bool]:
        """Idempotently register an incoming call by exotel_call_sid.

        Returns (call_session, created_new).
        """
        existing = self.repo.get_by_exotel_call_sid(meta.provider_call_id)
        if existing is not None:
            updated = self.repo.update(
                existing,
                {"webhook_event_count": (existing.webhook_event_count or 0) + 1},
            )
            return updated, False

        session = CallSession(
            provider=meta.provider,
            exotel_call_sid=meta.provider_call_id,
            caller_number=meta.caller_number,
            destination_number=meta.destination_number,
            direction=meta.direction,
            status=meta.status,
            selected_language=default_language,
            ai_state="idle",
            audio_active=False,
            sample_rate=sample_rate,
            webhook_event_count=1,
        )
        return self.repo.create(session), True

    def attach_stream(
        self,
        *,
        call_sid: str,
        stream_sid: str,
        caller_number: Optional[str] = None,
        destination_number: Optional[str] = None,
        sample_rate: int = 8000,
        default_language: str = "English",
    ) -> CallSession:
        existing = self.repo.get_by_exotel_call_sid(call_sid)
        if existing is None:
            existing = self.repo.create(
                CallSession(
                    provider="exotel",
                    exotel_call_sid=call_sid,
                    stream_sid=stream_sid,
                    caller_number=caller_number or "Unknown",
                    destination_number=destination_number or "MYSHOPZZY-EXOPHONE",
                    direction="incoming",
                    status="in_progress",
                    selected_language=default_language,
                    ai_state="listening",
                    audio_active=True,
                    sample_rate=sample_rate,
                    webhook_event_count=1,
                )
            )
            return existing

        updates: dict = {
            "stream_sid": stream_sid,
            "status": "in_progress",
            "ai_state": "listening",
            "audio_active": True,
            "sample_rate": sample_rate,
        }
        if caller_number and existing.caller_number == "Unknown":
            updates["caller_number"] = caller_number
        if destination_number and existing.destination_number in {"HEITS-EXOPHONE", "MYSHOPZZY-EXOPHONE"}:
            updates["destination_number"] = destination_number
        return self.repo.update(existing, updates)

    def apply_status_callback(self, meta: IncomingCallMetadata) -> CallSession:
        """Apply Exotel status callback idempotently without duplicating call rows."""
        existing = self.repo.get_by_exotel_call_sid(meta.provider_call_id)
        if existing is None:
            created = CallSession(
                provider=meta.provider,
                exotel_call_sid=meta.provider_call_id,
                caller_number=meta.caller_number,
                destination_number=meta.destination_number,
                direction=meta.direction,
                status=meta.status,
                duration_seconds=meta.duration_seconds,
                failure_reason=meta.failure_reason,
                ended_at=(
                    datetime.now(timezone.utc)
                    if meta.status in ("completed", "missed", "failed")
                    else None
                ),
                webhook_event_count=1,
            )
            return self.repo.create(created)

        # Idempotent status transition: don't downgrade completed/missed/failed back to ringing
        terminal_statuses = ("completed", "missed", "failed")
        next_status = (
            existing.status
            if existing.status in terminal_statuses and meta.status == "ringing"
            else meta.status
        )
        updates: dict = {
            "status": next_status,
            "webhook_event_count": (existing.webhook_event_count or 0) + 1,
        }
        if meta.duration_seconds > (existing.duration_seconds or 0):
            updates["duration_seconds"] = meta.duration_seconds
        if meta.failure_reason:
            updates["failure_reason"] = meta.failure_reason
        if next_status in terminal_statuses:
            updates["audio_active"] = False
            updates["ai_state"] = "ended"
            if existing.ended_at is None:
                updates["ended_at"] = datetime.now(timezone.utc)

        return self.repo.update(existing, updates)

    def update_live_state(
        self,
        call_session: CallSession,
        *,
        ai_state: Optional[str] = None,
        audio_active: Optional[bool] = None,
        language: Optional[str] = None,
    ) -> CallSession:
        updates = {}
        if ai_state is not None:
            updates["ai_state"] = ai_state
        if audio_active is not None:
            updates["audio_active"] = audio_active
        if language is not None:
            updates["selected_language"] = language
        if not updates:
            return call_session
        return self.repo.update(call_session, updates)

    def append_transcript(
        self,
        call_session_id: UUID,
        *,
        speaker: str,
        message_text: str,
        language: str,
    ) -> CallTranscript:
        seq = self.repo.get_next_sequence_number(call_session_id)
        entry = CallTranscript(
            call_session_id=call_session_id,
            speaker=speaker,
            message_text=message_text,
            language=language,
            sequence_number=seq,
        )
        return self.repo.add_transcript(entry)

    def complete_call(
        self,
        call_session: CallSession,
        *,
        status_value: str = "completed",
        failure_reason: Optional[str] = None,
    ) -> CallSession:
        now = datetime.now(timezone.utc)
        started = call_session.started_at
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        computed_duration = max(0, int((now - started).total_seconds()))
        duration = max(computed_duration, call_session.duration_seconds or 0)

        return self.repo.update(
            call_session,
            {
                "status": status_value,
                "ai_state": "ended",
                "audio_active": False,
                "ended_at": now,
                "duration_seconds": duration,
                "failure_reason": failure_reason or call_session.failure_reason,
            },
        )

    def save_summary(
        self,
        call_session_id: UUID,
        *,
        customer_issue: Optional[str],
        summary_text: str,
        resolution_status: str,
        follow_up_required: bool,
        escalation_status: str,
        lead_status: Optional[str] = None,
        business_type: Optional[str] = None,
        recommended_plan: Optional[str] = None,
        call_outcome: Optional[str] = None,
    ) -> CallSummary:
        return self.repo.upsert_summary(
            call_session_id,
            {
                "customer_issue": customer_issue,
                "summary_text": summary_text,
                "resolution_status": resolution_status,
                "follow_up_required": follow_up_required,
                "escalation_status": escalation_status,
                "lead_status": lead_status,
                "business_type": business_type,
                "recommended_plan": recommended_plan,
                "call_outcome": call_outcome,
            },
        )

    def list_calls(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status_filter: Optional[str] = None,
        search: Optional[str] = None,
    ) -> Tuple[List[CallSession], int, Dict[str, int]]:
        items, total = self.repo.list(
            limit=limit, offset=offset, status=status_filter, search=search
        )
        stats = self.repo.get_stats()
        return items, total, stats

    def get_call(self, call_id: UUID, *, include_relations: bool = True) -> CallSession:
        call = self.repo.get_by_id(call_id, include_relations=include_relations)
        if call is None:
            raise AppException(
                message="Call session not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="CALL_NOT_FOUND",
            )
        return call

    def get_transcripts(self, call_id: UUID) -> List[CallTranscript]:
        self.get_call(call_id, include_relations=False)
        return self.repo.list_transcripts(call_id)
