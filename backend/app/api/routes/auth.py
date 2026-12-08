"""Authentication, profile, and admin security audit log API routes."""

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_admin
from app.core.database import get_db
from app.models.user import User
from app.schemas.auth import (
    AuditLogOut,
    AuditLogsResponse,
    TokenResponse,
    UserLoginRequest,
    UserOut,
    UserRegisterRequest,
)
from app.services.audit_service import list_audit_logs
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["Authentication & Security"])


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register New Customer Account",
)
async def register_user(
    request: Request,
    payload: UserRegisterRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    ip_addr = request.client.host if request.client else None
    service = AuthService(db)
    user = service.register_customer(payload, ip_address=ip_addr)
    return service.issue_token_response(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate and Issue JWT Access Token",
)
async def login_user(
    request: Request,
    payload: UserLoginRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    ip_addr = request.client.host if request.client else None
    service = AuthService(db)
    user = service.authenticate(
        email=payload.email,
        password=payload.password,
        ip_address=ip_addr,
    )
    return service.issue_token_response(user)


@router.post(
    "/logout",
    summary="Revoke Current JWT Access Token",
)
async def logout_user(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    ip_addr = request.client.host if request.client else None
    token = getattr(request.state, "auth_token", "")
    AuthService(db).revoke_token(
        token=token, user=current_user, ip_address=ip_addr
    )
    return {"status": "ok", "message": "Logged out successfully."}


@router.get(
    "/me",
    response_model=UserOut,
    summary="Get Current Authenticated User Profile",
)
async def get_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(current_user)


@router.get(
    "/audit-logs",
    response_model=AuditLogsResponse,
    summary="List Security & Access Audit Logs (Admin Only)",
)
async def get_audit_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> AuditLogsResponse:
    items, total = list_audit_logs(db, limit=limit, offset=offset)
    return AuditLogsResponse(
        status="ok",
        items=[AuditLogOut.model_validate(item) for item in items],
        total=total,
    )
