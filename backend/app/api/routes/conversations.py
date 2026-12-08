"""Conversation CRUD endpoints backed by PostgreSQL + SQLAlchemy with RBAC isolation."""

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.core.exceptions import AppException
from app.models.conversation import Conversation
from app.models.user import User
from app.schemas.conversations import (
    ConversationCreate,
    ConversationDetailOut,
    ConversationMessageCreate,
    ConversationMessageOut,
    ConversationOut,
    ConversationsResponse,
    ConversationSummaryOut,
    ConversationSummaryUpsert,
    ConversationUpdate,
)
from app.services.audit_service import record_audit_event
from app.services.conversation_service import ConversationService


class TransferPayload(BaseModel):
    reason: Optional[str] = None


router = APIRouter(prefix="/conversations", tags=["Conversations"])


def _deny_forbidden(
    db: Session,
    request: Request,
    current_user: User,
    resource_id: str,
    detail: str,
) -> None:
    record_audit_event(
        db,
        action="ACCESS_DENIED",
        status="denied",
        user=current_user,
        resource_type="conversation",
        resource_id=resource_id,
        detail=detail,
        ip_address=request.client.host if request.client else None,
    )
    raise AppException(
        message=detail,
        status_code=status.HTTP_403_FORBIDDEN,
        code="FORBIDDEN",
    )


def _assert_conversation_access(
    db: Session,
    request: Request,
    current_user: User,
    conversation: Conversation,
) -> None:
    if current_user.role == "ADMIN":
        return
    if current_user.customer_id is None or conversation.customer_id != current_user.customer_id:
        _deny_forbidden(
            db,
            request,
            current_user,
            str(conversation.id),
            "You do not have permission to access another customer's conversation.",
        )


def _resolve_list_customer_scope(
    db: Session,
    request: Request,
    current_user: User,
    requested_customer_id: Optional[UUID],
) -> Optional[UUID]:
    if current_user.role == "ADMIN":
        return requested_customer_id
    if current_user.customer_id is None:
        _deny_forbidden(
            db,
            request,
            current_user,
            str(requested_customer_id or ""),
            "Customer profile is not linked to this account.",
        )
    if requested_customer_id is not None and requested_customer_id != current_user.customer_id:
        _deny_forbidden(
            db,
            request,
            current_user,
            str(requested_customer_id),
            "Customers can only query their own conversation records.",
        )
    return current_user.customer_id


@router.post(
    "",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create Conversation",
)
async def create_conversation(
    request: Request,
    payload: ConversationCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationOut:
    if current_user.role != "ADMIN":
        if current_user.customer_id is None or payload.customer_id != current_user.customer_id:
            _deny_forbidden(
                db,
                request,
                current_user,
                str(payload.customer_id),
                "Customers may only start conversations for their own profile.",
            )
    conversation = ConversationService(db).create_conversation(payload)
    return ConversationOut.model_validate(conversation)


@router.get(
    "",
    response_model=ConversationsResponse,
    summary="List Conversations",
)
async def list_conversations(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100, description="Maximum items to return."),
    offset: int = Query(default=0, ge=0, description="Pagination offset."),
    customer_id: Optional[UUID] = Query(default=None, description="Filter by customer UUID."),
    status_filter: Optional[str] = Query(default=None, alias="status", description="Filter by conversation status."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationsResponse:
    scoped_customer_id = _resolve_list_customer_scope(db, request, current_user, customer_id)
    items, total = ConversationService(db).list_conversations(
        limit=limit,
        offset=offset,
        customer_id=scoped_customer_id,
        status_filter=status_filter,
    )
    return ConversationsResponse(
        status="ok",
        implemented=True,
        items=[ConversationOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/live",
    response_model=ConversationsResponse,
    summary="List Live Conversations",
)
async def list_live_conversations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationsResponse:
    scoped_customer_id = None if current_user.role == "ADMIN" else current_user.customer_id
    if current_user.role != "ADMIN" and scoped_customer_id is None:
        return ConversationsResponse(
            status="ok", implemented=True, items=[], total=0, limit=limit, offset=offset
        )
    items, total = ConversationService(db).list_live_conversations(
        limit=limit, offset=offset, customer_id=scoped_customer_id
    )
    return ConversationsResponse(
        status="ok",
        implemented=True,
        items=[ConversationOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/history",
    response_model=ConversationsResponse,
    summary="List Conversation History",
)
async def list_conversation_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationsResponse:
    scoped_customer_id = None if current_user.role == "ADMIN" else current_user.customer_id
    if current_user.role != "ADMIN" and scoped_customer_id is None:
        return ConversationsResponse(
            status="ok", implemented=True, items=[], total=0, limit=limit, offset=offset
        )
    items, total = ConversationService(db).list_history_conversations(
        limit=limit, offset=offset, customer_id=scoped_customer_id
    )
    return ConversationsResponse(
        status="ok",
        implemented=True,
        items=[ConversationOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailOut,
    summary="Get Conversation Details",
)
async def get_conversation(
    request: Request,
    conversation_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationDetailOut:
    conversation = ConversationService(db).get_conversation(
        conversation_id, include_relations=True
    )
    _assert_conversation_access(db, request, current_user, conversation)
    return ConversationDetailOut.model_validate(conversation)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationOut,
    summary="Update Conversation",
)
async def update_conversation(
    request: Request,
    conversation_id: UUID,
    payload: ConversationUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationOut:
    service = ConversationService(db)
    existing = service.get_conversation(conversation_id, include_relations=False)
    _assert_conversation_access(db, request, current_user, existing)
    conversation = service.update_conversation(conversation_id, payload)
    return ConversationOut.model_validate(conversation)


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete Conversation",
)
async def delete_conversation(
    request: Request,
    conversation_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    service = ConversationService(db)
    existing = service.get_conversation(conversation_id, include_relations=False)
    _assert_conversation_access(db, request, current_user, existing)
    service.delete_conversation(conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationMessageOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add Conversation Message",
)
async def add_conversation_message(
    request: Request,
    conversation_id: UUID,
    payload: ConversationMessageCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationMessageOut:
    service = ConversationService(db)
    existing = service.get_conversation(conversation_id, include_relations=False)
    _assert_conversation_access(db, request, current_user, existing)
    message = service.add_message(conversation_id, payload)
    return ConversationMessageOut.model_validate(message)


@router.put(
    "/{conversation_id}/summary",
    response_model=ConversationSummaryOut,
    summary="Upsert Conversation Summary",
)
async def upsert_conversation_summary(
    request: Request,
    conversation_id: UUID,
    payload: ConversationSummaryUpsert,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationSummaryOut:
    service = ConversationService(db)
    existing = service.get_conversation(conversation_id, include_relations=False)
    _assert_conversation_access(db, request, current_user, existing)
    summary = service.upsert_summary(conversation_id, payload)
    return ConversationSummaryOut.model_validate(summary)


@router.post(
    "/{conversation_id}/transfer",
    response_model=ConversationOut,
    summary="Transfer Conversation to Human Support",
)
async def transfer_conversation(
    request: Request,
    conversation_id: UUID,
    payload: Optional[TransferPayload] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationOut:
    _ = payload
    service = ConversationService(db)
    existing = service.get_conversation(conversation_id, include_relations=False)
    _assert_conversation_access(db, request, current_user, existing)
    conversation = service.update_conversation(
        conversation_id, ConversationUpdate(status="transferred")
    )
    return ConversationOut.model_validate(conversation)
