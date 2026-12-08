"""Password hashing and JWT access token utilities."""

from datetime import datetime, timedelta, timezone
import logging
import secrets
from typing import Any, Dict, Optional, Tuple
import uuid

import bcrypt
import jwt

from app.core.config import settings

_logger = logging.getLogger("heits.security")
_EPHEMERAL_FALLBACK_SECRET: Optional[str] = None


class TokenValidationError(Exception):
    """Raised when a JWT access token is missing, malformed, or expired."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _get_signing_key() -> str:
    global _EPHEMERAL_FALLBACK_SECRET
    key = (settings.JWT_SECRET_KEY or settings.SECRET_KEY or "").strip()
    if key:
        return key
    if _EPHEMERAL_FALLBACK_SECRET is None:
        _logger.warning(
            "JWT_SECRET_KEY/SECRET_KEY is not configured; generating ephemeral process secret."
        )
        _EPHEMERAL_FALLBACK_SECRET = secrets.token_urlsafe(48)
    return _EPHEMERAL_FALLBACK_SECRET


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt with an auto-generated salt."""
    raw = (plain_password or "").encode("utf-8")
    return bcrypt.hashpw(raw, bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash in constant time."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except Exception:
        return False


def create_access_token(
    *,
    user_id: uuid.UUID,
    email: str,
    role: str,
    customer_id: Optional[uuid.UUID] = None,
    expires_minutes: Optional[int] = None,
) -> Tuple[str, str, datetime]:
    """Create a signed HS256 JWT access token returning (token, jti, expires_at)."""
    now = datetime.now(timezone.utc)
    ttl_mins = (
        int(expires_minutes)
        if expires_minutes is not None
        else int(settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    expires_at = now + timedelta(minutes=ttl_mins)
    jti = str(uuid.uuid4())

    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "customer_id": str(customer_id) if customer_id else None,
        "jti": jti,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }

    token = jwt.encode(
        payload,
        _get_signing_key(),
        algorithm=settings.JWT_ALGORITHM,
    )
    return token, jti, expires_at


def decode_access_token(token: str) -> Dict[str, Any]:
    """Validate and decode a JWT access token or raise TokenValidationError."""
    if not token or not token.strip():
        raise TokenValidationError("AUTH_REQUIRED", "Authentication token is required.")
    try:
        payload = jwt.decode(
            token.strip(),
            _get_signing_key(),
            algorithms=[settings.JWT_ALGORITHM],
        )
    except jwt.ExpiredSignatureError as exc:
        raise TokenValidationError(
            "TOKEN_EXPIRED", "Authentication token has expired. Please log in again."
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise TokenValidationError(
            "INVALID_TOKEN", "Invalid authentication token."
        ) from exc

    if payload.get("type") != "access" or not payload.get("sub") or not payload.get("jti"):
        raise TokenValidationError("INVALID_TOKEN", "Malformed access token claims.")

    return payload
