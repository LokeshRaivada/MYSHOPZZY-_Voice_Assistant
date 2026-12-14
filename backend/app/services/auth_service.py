"""Authentication, user registration, token revocation, and admin bootstrap service."""

from datetime import datetime, timezone
from typing import Optional
import uuid

from fastapi import status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import AppException
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.models.customer import Customer
from app.models.revoked_token import RevokedToken
from app.models.user import User
from app.schemas.auth import TokenResponse, UserOut, UserRegisterRequest
from app.services.audit_service import record_audit_event


class AuthService:
    """Handles user lifecycle, password verification, JWT issuance, and revocation."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_email(self, email: str) -> Optional[User]:
        stmt = select(User).where(User.email == email.strip().lower())
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_id(self, user_id: uuid.UUID) -> Optional[User]:
        stmt = select(User).where(User.id == user_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def register_customer(
        self,
        payload: UserRegisterRequest,
        *,
        ip_address: Optional[str] = None,
    ) -> User:
        """Register a new CUSTOMER account and link a Customer record in PostgreSQL."""
        existing = self.get_by_email(payload.email)
        if existing is not None:
            raise AppException(
                message="An account with this email already exists.",
                status_code=status.HTTP_409_CONFLICT,
                code="EMAIL_ALREADY_EXISTS",
            )

        # Reuse existing unlinked Customer record with the same email if present, or create one
        cust_stmt = select(Customer).where(Customer.email == payload.email)
        customer = self.db.execute(cust_stmt).scalar_one_or_none()
        if customer is None:
            customer = Customer(
                external_id=f"WEB-{uuid.uuid4().hex[:8].upper()}",
                name=payload.full_name,
                phone=payload.phone,
                email=payload.email,
                customer_type="New Customer",
                enquiry_category="Web Support",
                preferred_language=payload.preferred_language,
            )
            self.db.add(customer)
            self.db.flush()

        user = User(
            email=payload.email,
            full_name=payload.full_name,
            password_hash=hash_password(payload.password),
            role="CUSTOMER",
            is_active=True,
            customer_id=customer.id,
        )
        self.db.add(user)
        self.db.commit()
        self.db.refresh(user)

        record_audit_event(
            self.db,
            action="AUTH_REGISTER",
            status="success",
            user=user,
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        return user

    def create_admin_user(
        self,
        *,
        email: str,
        full_name: str,
        password: str,
    ) -> User:
        """Create an ADMIN account (used by bootstrap or privileged tests)."""
        cleaned_email = email.strip().lower()
        existing = self.get_by_email(cleaned_email)
        if existing is not None:
            return existing

        user = User(
            email=cleaned_email,
            full_name=full_name.strip(),
            password_hash=hash_password(password),
            role="ADMIN",
            is_active=True,
            customer_id=None,
        )
        self.db.add(user)
        self.db.commit()
        self.db.refresh(user)
        return user

    def authenticate(
        self,
        *,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
    ) -> User:
        cleaned_email = email.strip().lower()
        user = self.get_by_email(cleaned_email)
        if user is None or not verify_password(password, user.password_hash):
            record_audit_event(
                self.db,
                action="AUTH_LOGIN_FAILED",
                status="denied",
                actor_email=cleaned_email,
                detail="Invalid email or password.",
                ip_address=ip_address,
            )
            raise AppException(
                message="Invalid email or password.",
                status_code=status.HTTP_401_UNAUTHORIZED,
                code="INVALID_CREDENTIALS",
            )

        if not user.is_active:
            record_audit_event(
                self.db,
                action="AUTH_LOGIN_FAILED",
                status="denied",
                user=user,
                detail="Account is deactivated.",
                ip_address=ip_address,
            )
            raise AppException(
                message="User account is disabled.",
                status_code=status.HTTP_403_FORBIDDEN,
                code="INACTIVE_ACCOUNT",
            )

        user.last_login_at = datetime.now(timezone.utc)
        self.db.add(user)
        self.db.commit()
        self.db.refresh(user)

        record_audit_event(
            self.db,
            action="AUTH_LOGIN",
            status="success",
            user=user,
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        return user

    def issue_token_response(self, user: User) -> TokenResponse:
        token, _jti, _exp = create_access_token(
            user_id=user.id,
            email=user.email,
            role=user.role,
            customer_id=user.customer_id,
        )
        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=int(settings.ACCESS_TOKEN_EXPIRE_MINUTES) * 60,
            user=UserOut.model_validate(user),
        )

    def is_token_revoked(self, jti: str) -> bool:
        stmt = select(RevokedToken.id).where(RevokedToken.jti == jti)
        return self.db.execute(stmt).scalar_one_or_none() is not None

    def revoke_token(
        self,
        *,
        token: str,
        user: User,
        ip_address: Optional[str] = None,
    ) -> None:
        payload = decode_access_token(token)
        jti = payload["jti"]
        exp_ts = payload.get("exp")
        expires_at = (
            datetime.fromtimestamp(int(exp_ts), tz=timezone.utc)
            if exp_ts
            else datetime.now(timezone.utc)
        )
        if not self.is_token_revoked(jti):
            self.db.add(
                RevokedToken(
                    jti=jti,
                    user_id=user.id,
                    expires_at=expires_at,
                )
            )
            self.db.commit()

        record_audit_event(
            self.db,
            action="AUTH_LOGOUT",
            status="success",
            user=user,
            resource_type="token",
            resource_id=jti,
            ip_address=ip_address,
        )


def ensure_default_admin_exists(db: Session) -> Optional[User]:
    """Create initial ADMIN user from env variables if configured and not yet created."""
    admin_email = (settings.DEFAULT_ADMIN_EMAIL or "").strip().lower()
    admin_password = (settings.DEFAULT_ADMIN_PASSWORD or "").strip()
    if not admin_email or not admin_password:
        return None
    return AuthService(db).create_admin_user(
        email=admin_email,
        full_name=settings.DEFAULT_ADMIN_NAME or "MyShopzzy Admin",
        password=admin_password,
    )
