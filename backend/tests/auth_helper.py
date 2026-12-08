"""Shared test authentication helper issuing real signed JWTs for protected test suites."""

from typing import Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from fastapi.testclient import TestClient

from app.core.security import create_access_token
from app.models.user import User
from app.services.auth_service import AuthService


class AuthenticatedTestClient(TestClient):
    """TestClient that injects a real signed Bearer token into REST and /ws/voice calls."""

    def __init__(self, app, admin_token: str, **kwargs):
        super().__init__(app, **kwargs)
        self._admin_token = admin_token
        self.headers.update({"Authorization": f"Bearer {admin_token}"})

    def websocket_connect(self, url: str, subprotocols=None, **kwargs):
        if url.startswith("/ws/voice") and "token=" not in url:
            parsed = urlparse(url)
            params = dict(parse_qsl(parsed.query))
            params["token"] = self._admin_token
            url = urlunparse(parsed._replace(query=urlencode(params)))
        return super().websocket_connect(url, subprotocols=subprotocols, **kwargs)


def create_test_admin_credentials(
    TestingSessionLocal,
    *,
    email: str = "test.admin@heits.local",
    full_name: str = "HEITS Test Admin",
    password: str = "AdminTest#2026!",
) -> Tuple[User, str]:
    """Create (or reuse) a real ADMIN user in the test DB and return (user, jwt_token)."""
    with TestingSessionLocal() as db:
        admin = AuthService(db).create_admin_user(
            email=email,
            full_name=full_name,
            password=password,
        )
        token, _jti, _exp = create_access_token(
            user_id=admin.id,
            email=admin.email,
            role=admin.role,
            customer_id=admin.customer_id,
        )
        return admin, token
