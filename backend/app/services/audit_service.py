"""Security audit logging service writing to PostgreSQL and structured logger."""

import logging
from typing import List, Optional, Tuple
from uuid import UUID

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.audit_log import AuditLog
from app.models.user import User

security_logger = logging.getLogger("heits.security")


def record_audit_event(
    db: Optional[Session],
    *,
    action: str,
    status: str = "success",
    user: Optional[User] = None,
    actor_email: Optional[str] = None,
    actor_role: Optional[str] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[str] = None,
    detail: Optional[str] = None,
    ip_address: Optional[str] = None,
) -> None:
    """Persist a structured security/audit event without letting logging failures crash requests."""
    resolved_user_id: Optional[UUID] = user.id if user else None
    resolved_email = actor_email or (user.email if user else None)
    resolved_role = actor_role or (user.role if user else None)

    security_logger.info(
        "audit action=%s status=%s role=%s email=%s resource=%s:%s detail=%s",
        action,
        status,
        resolved_role,
        resolved_email,
        resource_type or "-",
        resource_id or "-",
        detail or "-",
    )

    if not settings.AUTH_AUDIT_LOG_ENABLED or db is None:
        return

    try:
        entry = AuditLog(
            user_id=resolved_user_id,
            actor_email=resolved_email,
            actor_role=resolved_role,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            status=status,
            detail=detail,
            ip_address=ip_address,
        )
        db.add(entry)
        db.commit()
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass


def list_audit_logs(
    db: Session, *, limit: int = 50, offset: int = 0
) -> Tuple[List[AuditLog], int]:
    total = int(db.execute(select(func.count(AuditLog.id))).scalar() or 0)
    stmt = (
        select(AuditLog)
        .order_by(desc(AuditLog.created_at))
        .limit(limit)
        .offset(offset)
    )
    items = list(db.execute(stmt).scalars().all())
    return items, total
