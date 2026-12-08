"""SQLAlchemy repository for incoming call sessions, transcripts, and summaries."""

from typing import Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.models.call_session import CallSession
from app.models.call_summary import CallSummary
from app.models.call_transcript import CallTranscript
from app.repositories.base import BaseRepository


class CallRepository(BaseRepository):
    """Database persistence for telephone call sessions, transcripts, and summaries."""

    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def get_by_id(
        self, call_id: UUID, *, include_relations: bool = False
    ) -> Optional[CallSession]:
        stmt = select(CallSession).where(CallSession.id == call_id)
        if include_relations:
            stmt = stmt.options(
                selectinload(CallSession.transcripts),
                joinedload(CallSession.summary),
            )
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_exotel_call_sid(
        self, exotel_call_sid: str, *, include_relations: bool = False
    ) -> Optional[CallSession]:
        stmt = select(CallSession).where(
            CallSession.exotel_call_sid == exotel_call_sid
        )
        if include_relations:
            stmt = stmt.options(
                selectinload(CallSession.transcripts),
                joinedload(CallSession.summary),
            )
        return self.db.execute(stmt).scalar_one_or_none()

    def create(self, call_session: CallSession) -> CallSession:
        self.db.add(call_session)
        self.db.commit()
        self.db.refresh(call_session)
        return call_session

    def update(self, call_session: CallSession, updates: dict) -> CallSession:
        for field, value in updates.items():
            setattr(call_session, field, value)
        self.db.add(call_session)
        self.db.commit()
        self.db.refresh(call_session)
        return call_session

    def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: Optional[str] = None,
        search: Optional[str] = None,
    ) -> Tuple[List[CallSession], int]:
        filters = []
        if status:
            filters.append(CallSession.status == status)
        if search:
            pattern = f"%{search.strip()}%"
            filters.append(
                CallSession.caller_number.ilike(pattern)
                | CallSession.exotel_call_sid.ilike(pattern)
                | CallSession.destination_number.ilike(pattern)
            )

        total = self.db.execute(
            select(func.count(CallSession.id)).where(*filters)
        ).scalar_one()

        stmt = (
            select(CallSession)
            .options(joinedload(CallSession.summary))
            .where(*filters)
            .order_by(CallSession.started_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(self.db.execute(stmt).scalars().all())
        return items, total

    def get_stats(self) -> Dict[str, int]:
        rows = list(self.db.execute(select(CallSession.status)).scalars().all())
        return {
            "total_incoming_calls": len(rows),
            "active_calls": sum(1 for s in rows if s in ("ringing", "in_progress")),
            "completed_calls": sum(1 for s in rows if s == "completed"),
            "missed_calls": sum(1 for s in rows if s in ("missed", "failed")),
        }

    def get_next_sequence_number(self, call_session_id: UUID) -> int:
        current = self.db.execute(
            select(func.max(CallTranscript.sequence_number)).where(
                CallTranscript.call_session_id == call_session_id
            )
        ).scalar_one()
        return (current or 0) + 1

    def add_transcript(self, entry: CallTranscript) -> CallTranscript:
        self.db.add(entry)
        self.db.commit()
        self.db.refresh(entry)
        return entry

    def list_transcripts(self, call_session_id: UUID) -> List[CallTranscript]:
        stmt = (
            select(CallTranscript)
            .where(CallTranscript.call_session_id == call_session_id)
            .order_by(CallTranscript.sequence_number.asc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def upsert_summary(
        self, call_session_id: UUID, summary_data: dict
    ) -> CallSummary:
        existing = self.db.execute(
            select(CallSummary).where(CallSummary.call_session_id == call_session_id)
        ).scalar_one_or_none()

        if existing is None:
            summary = CallSummary(call_session_id=call_session_id, **summary_data)
            self.db.add(summary)
            self.db.commit()
            self.db.refresh(summary)
            return summary

        for field, value in summary_data.items():
            setattr(existing, field, value)
        self.db.add(existing)
        self.db.commit()
        self.db.refresh(existing)
        return existing
