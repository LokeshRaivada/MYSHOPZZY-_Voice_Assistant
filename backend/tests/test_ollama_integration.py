"""Phase 1 tests for local Ollama (qwen2.5:3b) + RAG + PostgreSQL + WebSocket integration."""

import io
import os
import sys
from pathlib import Path

import httpx
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.api.routes import voice_ws as voice_ws_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import ollama_service as ollama_module  # noqa: E402
from app.services import voice_orchestrator as orch_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def ollama_test_engine():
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
def ollama_client(ollama_test_engine, monkeypatch):
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=ollama_test_engine, class_=Session
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client

    app.dependency_overrides.clear()


def test_ollama_health_and_error_handling(ollama_client: TestClient, monkeypatch):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    # 1. Mock Ollama unreachable
    class UnreachableClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *args, **kwargs):
            raise httpx.ConnectError("Connection refused")

        async def post(self, *args, **kwargs):
            raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(ollama_module.httpx, "AsyncClient", UnreachableClient)

    status_res = ollama_client.get("/api/v1/voice/status").json()
    assert status_res["llm"]["provider"] == "ollama"
    assert status_res["ollama"]["reachable"] is False

    with ollama_client.websocket_connect("/ws/voice?language=English") as ws:
        started = ws.receive_json()
        assert started["llm"]["provider"] == "ollama"
        ws.send_json({"type": "user_message", "text": "Hello"})
        assert ws.receive_json()["state"] == "processing"
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "OLLAMA_UNAVAILABLE"

    # 2. Mock Ollama running but model missing (404 on /api/chat)
    class MissingModelClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, *args, **kwargs):
            return httpx.Response(
                200,
                json={"models": [{"name": "llama3:latest"}]},
                request=httpx.Request("GET", url),
            )

        async def post(self, url, *args, **kwargs):
            return httpx.Response(
                404,
                json={"error": "model not found"},
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(ollama_module.httpx, "AsyncClient", MissingModelClient)
    status_missing = ollama_client.get("/api/v1/voice/status").json()
    assert status_missing["ollama"]["reachable"] is True
    assert status_missing["ollama"]["model_available"] is False

    with ollama_client.websocket_connect("/ws/voice?language=English") as ws:
        ws.receive_json()
        ws.send_json({"type": "user_message", "text": "Hello"})
        ws.receive_json()
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "OLLAMA_MODEL_NOT_FOUND"


def test_ollama_rag_grounding_and_context_via_websocket(
    ollama_client: TestClient, monkeypatch
):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph(
        "HEITS office support hours are Monday to Friday from 9:30 AM to 6:30 PM IST."
    )
    d.save(buf)

    up = ollama_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Hours.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    captured = []

    class MockOllamaClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, *args, **kwargs):
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5:3b"}]},
                request=httpx.Request("GET", url),
            )

        async def post(self, url, json=None, **kwargs):
            captured.append({"url": url, "json": json})
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "HEITS office support hours are Monday to Friday, 9:30 AM to 6:30 PM IST.",
                    }
                },
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(ollama_module.httpx, "AsyncClient", MockOllamaClient)

    with ollama_client.websocket_connect("/ws/voice?language=English") as ws:
        started = ws.receive_json()
        conv_id = started["conversation_id"]

        ws.send_json(
            {"type": "user_message", "text": "What are HEITS office support hours?"}
        )
        assert ws.receive_json()["state"] == "processing"
        res1 = ws.receive_json()
        assert res1["type"] == "ai_response"
        assert res1["mode"] == "ollama"
        assert res1["model"] == "qwen2.5:3b"
        assert res1["grounded"] is True
        assert "9:30 AM" in res1["text"]

        # Follow-up question verifies multi-turn history is passed to Ollama
        ws.send_json({"type": "user_message", "text": "Are you open on weekends?"})
        assert ws.receive_json()["state"] == "processing"
        res2 = ws.receive_json()
        assert res2["type"] == "ai_response"

        ws.send_json({"type": "end_session", "duration_seconds": 25})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"

    # Confirm RAG context was injected into Ollama prompt and history grew on turn 2
    assert any(
        "9:30 AM to 6:30 PM IST" in m["content"] for m in captured[0]["json"]["messages"]
    )
    assert len(captured[1]["json"]["messages"]) > len(captured[0]["json"]["messages"])

    detail = ollama_client.get(f"/api/v1/conversations/{conv_id}").json()
    assert len(detail["messages"]) == 4

    ollama_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


@pytest.mark.skipif(
    not os.getenv("TEST_LIVE_OLLAMA"),
    reason="Set TEST_LIVE_OLLAMA=1 when Ollama + qwen2.5:3b are running locally.",
)
def test_live_ollama_qwen25_3b_rag(ollama_client: TestClient, monkeypatch):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    status_res = ollama_client.get("/api/v1/voice/status").json()
    assert status_res["ollama"]["reachable"] is True
    assert status_res["ollama"]["model_available"] is True

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph(
        "HEITS AI Voice Assistant warranty period is 24 months for enterprise deployments."
    )
    d.save(buf)
    up = ollama_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Warranty.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    doc_id = up.json()["id"]

    with ollama_client.websocket_connect("/ws/voice?language=English") as ws:
        ws.receive_json()
        ws.send_json(
            {
                "type": "user_message",
                "text": "What is the warranty period for HEITS enterprise deployments?",
            }
        )
        assert ws.receive_json()["state"] == "processing"
        ai_res = ws.receive_json()
        assert ai_res["type"] == "ai_response"
        assert ai_res["mode"] == "ollama"
        assert "24" in ai_res["text"]

    ollama_client.delete(f"/api/v1/knowledge/documents/{doc_id}")
