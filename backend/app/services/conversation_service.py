"""Conversation business service."""

from typing import List, Optional, Tuple
from uuid import UUID

from fastapi import status
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.conversation import Conversation
from app.models.conversation_message import ConversationMessage
from app.models.conversation_summary import ConversationSummary
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.customer_repository import CustomerRepository
from app.schemas.conversations import (
    ConversationCreate,
    ConversationMessageCreate,
    ConversationSummaryUpsert,
    ConversationUpdate,
)

LIVE_STATUSES = ("active", "listening", "processing", "speaking")
HISTORY_STATUSES = ("resolved", "transferred", "follow_up", "dropped")


class ConversationService:
    """Orchestrates conversation CRUD, messages, and summaries."""

    def __init__(self, db: Session) -> None:
        self.repo = ConversationRepository(db)
        self.customer_repo = CustomerRepository(db)

    def create_conversation(self, payload: ConversationCreate) -> Conversation:
        customer = self.customer_repo.get_by_id(payload.customer_id)
        if customer is None:
            raise AppException(
                message="Referenced customer_id does not exist.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="CUSTOMER_NOT_FOUND",
            )
        conversation = Conversation(**payload.model_dump())
        return self.repo.create(conversation)

    def list_conversations(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        customer_id: Optional[UUID] = None,
        status_filter: Optional[str] = None,
    ) -> Tuple[List[Conversation], int]:
        return self.repo.list(
            limit=limit,
            offset=offset,
            customer_id=customer_id,
            status=status_filter,
        )

    def list_live_conversations(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        customer_id: Optional[UUID] = None,
    ) -> Tuple[List[Conversation], int]:
        return self.repo.list(
            limit=limit,
            offset=offset,
            customer_id=customer_id,
            statuses=LIVE_STATUSES,
        )

    def list_history_conversations(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        customer_id: Optional[UUID] = None,
    ) -> Tuple[List[Conversation], int]:
        return self.repo.list(
            limit=limit,
            offset=offset,
            customer_id=customer_id,
            statuses=HISTORY_STATUSES,
        )

    def get_conversation(
        self, conversation_id: UUID, *, include_relations: bool = True
    ) -> Conversation:
        conversation = self.repo.get_by_id(
            conversation_id, include_relations=include_relations
        )
        if conversation is None:
            raise AppException(
                message="Conversation not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="CONVERSATION_NOT_FOUND",
            )
        return conversation

    def update_conversation(
        self, conversation_id: UUID, payload: ConversationUpdate
    ) -> Conversation:
        conversation = self.get_conversation(conversation_id, include_relations=False)
        updates = payload.model_dump(exclude_unset=True)
        if not updates:
            return conversation
        return self.repo.update(conversation, updates)

    def delete_conversation(self, conversation_id: UUID) -> None:
        conversation = self.get_conversation(conversation_id, include_relations=False)
        self.repo.delete(conversation)

    def add_message(
        self, conversation_id: UUID, payload: ConversationMessageCreate
    ) -> ConversationMessage:
        self.get_conversation(conversation_id, include_relations=False)
        seq = (
            payload.sequence_number
            if payload.sequence_number is not None
            else self.repo.get_next_sequence_number(conversation_id)
        )
        msg = ConversationMessage(
            conversation_id=conversation_id,
            speaker=payload.speaker,
            content=payload.content,
            sequence_number=seq,
        )
        return self.repo.add_message(msg)

    def upsert_summary(
        self, conversation_id: UUID, payload: ConversationSummaryUpsert
    ) -> ConversationSummary:
        self.get_conversation(conversation_id, include_relations=False)
        return self.repo.upsert_summary(conversation_id, payload.model_dump())
