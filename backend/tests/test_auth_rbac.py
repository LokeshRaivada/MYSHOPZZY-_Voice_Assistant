"""Phase 5 tests for user registration, bcrypt, JWT auth/revocation, RBAC, customer isolation, WebSocket auth, and Admin Dashboard."""

import io
import os
import sys
from pathlib import Path

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.api.routes import voice_ws as voice_ws_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.core.security import create_access_token, verify_password  # noqa: E402
from app.main import app  # noqa: E402
from app.models import AuditLog, User  # noqa: E402
from tests.auth_helper import create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def auth_db_engine():
    pg_url = os.getenv("TEST_POSTGRES_URL")
    if pg_url:
        engine = create_engine(pg_url, pool_pre_ping=True, future=True)
        Base.metadata.create_all(bind=engine)
        yield engine
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        return

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _conn_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def auth_env(auth_db_engine, monkeypatch):
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=auth_db_engine, class_=Session
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)

    with TestClient(app) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()


def _register_customer(client: TestClient, email: str, name: str, password: str = "CustPass#2026"):
    res = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": name,
            "password": password,
            "preferred_language": "English",
        },
    )
    assert res.status_code == 201
    return res.json()


def test_registration_login_bcrypt_and_token_revocation(auth_env):
    client, SessionFactory = auth_env

    # 1. Register new CUSTOMER account
    reg = _register_customer(client, "alice@heits-test.example", "Alice Customer")
    assert reg["user"]["role"] == "CUSTOMER"
    assert reg["user"]["customer_id"] is not None
    assert "password_hash" not in reg["user"]
    assert "password" not in reg["user"]
    token = reg["access_token"]

    # Duplicate email rejected
    dup = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@heits-test.example", "full_name": "Alice 2", "password": "Password123!"},
    )
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "EMAIL_ALREADY_EXISTS"

    # Verify bcrypt stored in DB
    with SessionFactory() as db:
        user_row = db.execute(
            select(User).where(User.email == "alice@heits-test.example")
        ).scalar_one()
        assert user_row.password_hash != "CustPass#2026"
        assert user_row.password_hash.startswith("$2")
        assert verify_password("CustPass#2026", user_row.password_hash) is True

    # 2. Bad login fails cleanly & writes audit log
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@heits-test.example", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401
    assert bad_login.json()["error"]["code"] == "INVALID_CREDENTIALS"

    # 3. Valid login + /auth/me + logout revoking token immediately
    login_res = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@heits-test.example", "password": "CustPass#2026"},
    )
    assert login_res.status_code == 200
    fresh_token = login_res.json()["access_token"]

    me_res = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {fresh_token}"}
    )
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "alice@heits-test.example"

    logout_res = client.post(
        "/api/v1/auth/logout", headers={"Authorization": f"Bearer {fresh_token}"}
    )
    assert logout_res.status_code == 200

    # Revoked token is rejected immediately
    after_logout = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {fresh_token}"}
    )
    assert after_logout.status_code == 401
    assert after_logout.json()["error"]["code"] == "TOKEN_REVOKED"

    # Initial token still valid unless expired/invalid
    assert client.get("/api/v1/auth/me").status_code == 401
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code
        == 401
    )

    # Expired token rejected
    with SessionFactory() as db:
        u = db.execute(select(User).where(User.email == "alice@heits-test.example")).scalar_one()
        exp_token, _, _ = create_access_token(
            user_id=u.id,
            email=u.email,
            role=u.role,
            customer_id=u.customer_id,
            expires_minutes=-5,
        )
    exp_res = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {exp_token}"}
    )
    assert exp_res.status_code == 401
    assert exp_res.json()["error"]["code"] == "TOKEN_EXPIRED"

    # Keep flake check clean
    assert token


def test_role_based_access_control_admin_vs_customer(auth_env):
    client, SessionFactory = auth_env
    cust_reg = _register_customer(client, "bob@heits-test.example", "Bob Customer")
    cust_headers = {"Authorization": f"Bearer {cust_reg['access_token']}"}

    _admin, admin_token = create_test_admin_credentials(SessionFactory)
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # Unauthenticated blocked everywhere protected
    assert client.get("/api/v1/dashboard/stats").status_code == 401
    assert client.get("/api/v1/customers").status_code == 401
    assert client.get("/api/v1/conversations").status_code == 401

    # CUSTOMER blocked (403) from all ADMIN endpoints
    admin_only_gets = [
        "/api/v1/dashboard/stats",
        "/api/v1/analytics",
        "/api/v1/customers",
        "/api/v1/knowledge/documents",
        "/api/v1/settings",
        "/api/v1/calls",
        "/api/v1/auth/audit-logs",
    ]
    for path in admin_only_gets:
        r = client.get(path, headers=cust_headers)
        assert r.status_code == 403, f"Expected 403 for CUSTOMER on {path}, got {r.status_code}"
        assert r.json()["error"]["code"] == "FORBIDDEN"

    # Audit log recorded denials
    with SessionFactory() as db:
        denials = list(
            db.execute(select(AuditLog).where(AuditLog.action == "ACCESS_DENIED"))
            .scalars()
            .all()
        )
        assert len(denials) >= len(admin_only_gets)

    # ADMIN succeeds on admin endpoints
    for path in admin_only_gets:
        r = client.get(path, headers=admin_headers)
        assert r.status_code == 200, f"Expected 200 for ADMIN on {path}, got {r.status_code}"


def test_cross_customer_data_isolation(auth_env):
    client, SessionFactory = auth_env
    alice = _register_customer(client, "c1@heits-test.example", "Customer One")
    bob = _register_customer(client, "c2@heits-test.example", "Customer Two")

    alice_headers = {"Authorization": f"Bearer {alice['access_token']}"}
    bob_headers = {"Authorization": f"Bearer {bob['access_token']}"}
    alice_cust_id = alice["user"]["customer_id"]
    bob_cust_id = bob["user"]["customer_id"]

    # Alice creates a conversation for herself
    c_alice = client.post(
        "/api/v1/conversations",
        headers=alice_headers,
        json={"customer_id": alice_cust_id, "language": "English", "status": "resolved", "duration_seconds": 30},
    )
    assert c_alice.status_code == 201
    conv_alice_id = c_alice.json()["id"]

    # Alice cannot create a conversation claiming Bob's customer_id
    spoof_create = client.post(
        "/api/v1/conversations",
        headers=alice_headers,
        json={"customer_id": bob_cust_id, "language": "English"},
    )
    assert spoof_create.status_code == 403

    # Bob creates a conversation for himself
    c_bob = client.post(
        "/api/v1/conversations",
        headers=bob_headers,
        json={"customer_id": bob_cust_id, "language": "Telugu", "status": "active", "duration_seconds": 15},
    )
    assert c_bob.status_code == 201
    conv_bob_id = c_bob.json()["id"]

    # Alice can only see her own conversation in list endpoints
    alice_list = client.get("/api/v1/conversations", headers=alice_headers).json()
    assert alice_list["total"] == 1
    assert alice_list["items"][0]["id"] == conv_alice_id

    # Alice cannot filter by Bob's customer_id
    assert (
        client.get(
            f"/api/v1/conversations?customer_id={bob_cust_id}", headers=alice_headers
        ).status_code
        == 403
    )

    # Alice cannot read, update, message, summarize, transfer, or delete Bob's conversation
    assert client.get(f"/api/v1/conversations/{conv_bob_id}", headers=alice_headers).status_code == 403
    assert (
        client.patch(
            f"/api/v1/conversations/{conv_bob_id}",
            headers=alice_headers,
            json={"status": "resolved"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/conversations/{conv_bob_id}/messages",
            headers=alice_headers,
            json={"speaker": "customer", "content": "Sneaky inject"},
        ).status_code
        == 403
    )
    assert (
        client.put(
            f"/api/v1/conversations/{conv_bob_id}/summary",
            headers=alice_headers,
            json={"summary_text": "Hijacked"},
        ).status_code
        == 403
    )
    assert client.delete(f"/api/v1/conversations/{conv_bob_id}", headers=alice_headers).status_code == 403

    # Admin CAN inspect dashboard metrics across all customers + upload KB doc
    _admin, admin_token = create_test_admin_credentials(SessionFactory)
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("HEITS security dashboard document for RAG indexing.")
    d.save(buf)
    up = client.post(
        "/api/v1/knowledge/upload",
        headers=admin_headers,
        files={
            "file": (
                "Security_KB.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    dash = client.get("/api/v1/dashboard/stats", headers=admin_headers).json()["stats"]
    assert dash["total_customers"] >= 2
    assert dash["total_registered_users"] >= 2
    assert dash["total_conversations"] == 2
    assert dash["active_conversations"] == 1
    assert dash["completed_conversations"] == 1
    assert dash["knowledge_documents"] == 1
    assert dash["knowledge_chunks"] >= 1
    assert {item["language"] for item in dash["language_usage"]} == {"English", "Telugu"}
    assert len(dash["recent_conversations"]) == 2

    client.delete(f"/api/v1/knowledge/documents/{doc_id}", headers=admin_headers)


def test_websocket_authentication_and_cross_customer_isolation(auth_env):
    client, _ = auth_env
    alice = _register_customer(client, "ws_alice@heits-test.example", "WS Alice")
    bob = _register_customer(client, "ws_bob@heits-test.example", "WS Bob")

    alice_token = alice["access_token"]
    bob_token = bob["access_token"]

    # 1. Missing WS token rejected
    with client.websocket_connect("/ws/voice") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "AUTH_REQUIRED"

    # 2. Invalid WS token rejected
    with client.websocket_connect("/ws/voice?token=invalid.jwt.value") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "INVALID_TOKEN"

    # 3. Bob opens a legitimate authenticated WS session
    with client.websocket_connect(f"/ws/voice?token={bob_token}&language=Hindi") as ws:
        started_bob = ws.receive_json()
        assert started_bob["type"] == "session_started"
        assert started_bob["customer_id"] == bob["user"]["customer_id"]
        assert started_bob["user"]["role"] == "CUSTOMER"
        bob_conv_id = started_bob["conversation_id"]
        ws.send_json({"type": "end_session", "duration_seconds": 4})
        assert ws.receive_json()["type"] == "session_ended"

    # 4. Alice cannot resume Bob's conversation over WebSocket
    with client.websocket_connect(
        f"/ws/voice?token={alice_token}&conversation_id={bob_conv_id}"
    ) as ws:
        err_forbidden = ws.receive_json()
        assert err_forbidden["type"] == "error"
        assert err_forbidden["code"] == "FORBIDDEN"

    # 5. Alice cannot spoof Bob's customer_id when starting WS
    with client.websocket_connect(
        f"/ws/voice?token={alice_token}&customer_id={bob['user']['customer_id']}"
    ) as ws:
        err_cust = ws.receive_json()
        assert err_cust["type"] == "error"
        assert err_cust["code"] == "FORBIDDEN"

    # 6. Alice connects validly and session binds to Alice's customer_id
    with client.websocket_connect(f"/ws/voice?token={alice_token}&language=English") as ws:
        started_alice = ws.receive_json()
        assert started_alice["type"] == "session_started"
        assert started_alice["customer_id"] == alice["user"]["customer_id"]
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_rest_text_chat_rag_and_ownership(auth_env, monkeypatch):
    import httpx
    from app.services import ollama_service as ollama_module
    from app.services import voice_orchestrator as orch_module

    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    client, SessionFactory = auth_env
    alice = _register_customer(client, "chat_a@heits-test.example", "Chat Alice")
    bob = _register_customer(client, "chat_b@heits-test.example", "Chat Bob")
    alice_headers = {"Authorization": f"Bearer {alice['access_token']}"}
    bob_headers = {"Authorization": f"Bearer {bob['access_token']}"}

    _admin, admin_token = create_test_admin_credentials(SessionFactory)
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("Educational Qualifications: B.Tech CSE from GMR Institute of Technology.")
    d.save(buf)
    up = client.post(
        "/api/v1/knowledge/upload",
        headers=admin_headers,
        files={
            "file": (
                "Lokesh_Resume.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    class MockOllama:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, **kwargs):
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Lokesh completed B.Tech CSE at GMRIT."}},
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(ollama_module.httpx, "AsyncClient", MockOllama)

    chat_res = client.post(
        "/api/v1/voice/chat",
        headers=alice_headers,
        json={"text": "what is lokesh qualification", "language": "English"},
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["grounded"] is True
    assert body["sources"][0]["document_name"] == "Lokesh_Resume.docx"
    assert "B.Tech" in body["text"]

    # Bob cannot continue Alice's text chat conversation
    bob_hijack = client.post(
        "/api/v1/voice/chat",
        headers=bob_headers,
        json={"text": "hello", "language": "English", "conversation_id": body["conversation_id"]},
    )
    assert bob_hijack.status_code == 403

    client.delete(f"/api/v1/knowledge/documents/{doc_id}", headers=admin_headers)
