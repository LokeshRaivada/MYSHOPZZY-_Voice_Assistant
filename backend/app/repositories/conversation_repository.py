"""Conversation SQLAlchemy repository."""

from typing import List, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.models.conversation import Conversation
from app.models.conversation_message import ConversationMessage
from app.models.conversation_summary import ConversationSummary
from app.repositories.base import BaseRepository


class ConversationRepository(BaseRepository):
    """Database CRUD operations for Conversation, Messages, and Summary."""

    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def create(self, conversation: Conversation) -> Conversation:
        self.db.add(conversation)
        self.db.commit()
        self.db.refresh(conversation)
        return conversation

    def get_by_id(
        self, conversation_id: UUID, *, include_relations: bool = False
    ) -> Optional[Conversation]:
        stmt = select(Conversation).where(Conversation.id == conversation_id)
        if include_relations:
            stmt = stmt.options(
                selectinload(Conversation.messages),
                joinedload(Conversation.summary),
            )
        return self.db.execute(stmt).scalar_one_or_none()

    def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        customer_id: Optional[UUID] = None,
        status: Optional[str] = None,
        statuses: Optional[Sequence[str]] = None,
    ) -> Tuple[List[Conversation], int]:
        filters = []
        if customer_id is not None:
            filters.append(Conversation.customer_id == customer_id)
        if status:
            filters.append(Conversation.status == status)
        if statuses:
            filters.append(Conversation.status.in_(statuses))

        count_stmt = select(func.count(Conversation.id)).where(*filters)
        total = self.db.execute(count_stmt).scalar_one()

        items_stmt = (
            select(Conversation)
            .where(*filters)
            .order_by(Conversation.started_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(self.db.execute(items_stmt).scalars().all())
        return items, total

    def update(self, conversation: Conversation, updates: dict) -> Conversation:
        for field, value in updates.items():
            setattr(conversation, field, value)
        self.db.add(conversation)
        self.db.commit()
        self.db.refresh(conversation)
        return conversation

    def delete(self, conversation: Conversation) -> None:
        self.db.delete(conversation)
        self.db.commit()

    def get_next_sequence_number(self, conversation_id: UUID) -> int:
        stmt = select(func.max(ConversationMessage.sequence_number)).where(
            ConversationMessage.conversation_id == conversation_id
        )
        current_max = self.db.execute(stmt).scalar_one()
        return (current_max or 0) + 1

    def add_message(self, message: ConversationMessage) -> ConversationMessage:
        self.db.add(message)
        self.db.commit()
        self.db.refresh(message)
        return message

    def upsert_summary(
        self, conversation_id: UUID, summary_data: dict
    ) -> ConversationSummary:
        stmt = select(ConversationSummary).where(
            ConversationSummary.conversation_id == conversation_id
        )
        existing = self.db.execute(stmt).scalar_one_or_none()

        if existing is None:
            summary = ConversationSummary(
                conversation_id=conversation_id, **summary_data
            )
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
