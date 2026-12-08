"""FastAPI authentication and role-based access control (RBAC) dependencies."""

from typing import Optional
import uuid

from fastapi import Depends, Request, WebSocket, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.exceptions import AppException
from app.core.security import TokenValidationError, decode_access_token
from app.models.user import User
from app.services.audit_service import record_audit_event
from app.services.auth_service import AuthService

bearer_scheme = HTTPBearer(auto_error=False)


def _client_ip(request: Optional[Request]) -> Optional[str]:
    if request and request.client:
        return request.client.host
    return None


async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Validate Bearer JWT token, verify non-revoked & active user, and return User."""
    if credentials is None or not credentials.credentials:
        raise AppException(
            message="Authentication credentials were not provided.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="AUTH_REQUIRED",
        )

    token = credentials.credentials
    try:
        payload = decode_access_token(token)
    except TokenValidationError as exc:
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            code=exc.code,
        ) from exc

    auth_service = AuthService(db)
    if auth_service.is_token_revoked(payload["jti"]):
        raise AppException(
            message="Session has been logged out. Please log in again.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="TOKEN_REVOKED",
        )

    try:
        user_uuid = uuid.UUID(payload["sub"])
    except (ValueError, KeyError) as exc:
        raise AppException(
            message="Invalid token subject.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="INVALID_TOKEN",
        ) from exc

    user = auth_service.get_by_id(user_uuid)
    if user is None:
        raise AppException(
            message="Authenticated user no longer exists.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="INVALID_TOKEN",
        )
    if not user.is_active:
        raise AppException(
            message="User account is disabled.",
            status_code=status.HTTP_403_FORBIDDEN,
            code="INACTIVE_ACCOUNT",
        )

    request.state.auth_token = token
    return user


async def require_admin(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> User:
    """Restrict access to users with the ADMIN role."""
    if current_user.role != "ADMIN":
        record_audit_event(
            db,
            action="ACCESS_DENIED",
            status="denied",
            user=current_user,
            resource_type="endpoint",
            resource_id=str(request.url.path),
            detail="Admin role required.",
            ip_address=_client_ip(request),
        )
        raise AppException(
            message="Administrator privileges are required for this action.",
            status_code=status.HTTP_403_FORBIDDEN,
            code="FORBIDDEN",
        )
    return current_user


def authenticate_websocket_user(
    websocket: WebSocket, db: Session
) -> tuple[Optional[User], Optional[str], Optional[str]]:
    """Authenticate a WebSocket connection using ?token=... or Authorization Bearer header."""
    token = (websocket.query_params.get("token") or "").strip()
    if not token:
        auth_header = (websocket.headers.get("authorization") or "").strip()
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

    ip_addr = websocket.client.host if websocket.client else None

    if not token:
        record_audit_event(
            db,
            action="WS_AUTH_FAILED",
            status="denied",
            resource_type="websocket",
            resource_id="/ws/voice",
            detail="Missing WebSocket JWT token.",
            ip_address=ip_addr,
        )
        return None, "AUTH_REQUIRED", "Authentication token is required for WebSocket access."

    try:
        payload = decode_access_token(token)
    except TokenValidationError as exc:
        record_audit_event(
            db,
            action="WS_AUTH_FAILED",
            status="denied",
            resource_type="websocket",
            resource_id="/ws/voice",
            detail=exc.code,
            ip_address=ip_addr,
        )
        return None, exc.code, exc.message

    auth_service = AuthService(db)
    if auth_service.is_token_revoked(payload["jti"]):
        return None, "TOKEN_REVOKED", "Session token has been logged out."

    try:
        user_uuid = uuid.UUID(payload["sub"])
    except (ValueError, KeyError):
        return None, "INVALID_TOKEN", "Invalid authentication token."

    user = auth_service.get_by_id(user_uuid)
    if user is None or not user.is_active:
        return None, "INVALID_TOKEN", "User account is unavailable or disabled."

    return user, None, None
