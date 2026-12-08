"""Database connection, SQLAlchemy model, health, and Customer/Conversation CRUD tests."""

import os
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.core import database as db_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402
from app.models import (  # noqa: E402
    ApplicationSetting,
    Conversation,
    ConversationMessage,
    ConversationSummary,
    Customer,
    DocumentChunk,
    KnowledgeDocument,
)


@pytest.fixture()
def test_db_engine():
    """Provide an isolated SQLAlchemy engine for schema & CRUD tests.

    Uses TEST_POSTGRES_URL when provided; otherwise uses an isolated in-memory
    SQLAlchemy engine with foreign keys enabled.
    """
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
    def _enable_sqlite_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def db_session(test_db_engine):
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_db_engine, class_=Session
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def api_client(test_db_engine):
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_db_engine, class_=Session
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)
    with AuthenticatedTestClient(app, admin_token) as client:
        yield client
    app.dependency_overrides.clear()


def test_all_domain_models_registered_with_indexes():
    expected_tables = {
        "customers",
        "conversations",
        "conversation_messages",
        "conversation_summaries",
        "knowledge_documents",
        "document_chunks",
        "application_settings",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))


def test_model_creation_and_relationships(db_session: Session):
    customer = Customer(
        external_id="CUST-TEST-001",
        name="Test Customer",
        phone="+91 98000 00001",
        email="test.customer@example.com",
        customer_type="New Customer",
        enquiry_category="AI & Software Solutions",
    )
    db_session.add(customer)
    db_session.commit()
    db_session.refresh(customer)

    conversation = Conversation(
        customer_id=customer.id,
        channel="web_voice",
        status="active",
        language="English",
        enquiry_category="AI & Software Solutions",
    )
    db_session.add(conversation)
    db_session.commit()
    db_session.refresh(conversation)

    msg = ConversationMessage(
        conversation_id=conversation.id,
        speaker="customer",
        content="Can HEITS build a custom voice assistant?",
        sequence_number=1,
    )
    summary = ConversationSummary(
        conversation_id=conversation.id,
        summary_text="Customer asked about custom AI voice assistants.",
        resolution_status="resolved",
        sentiment="positive",
    )
    doc = KnowledgeDocument(
        name="HEITS_Overview.pdf",
        file_type="PDF",
        file_size_bytes=102400,
        processing_status="pending",
        chunk_count=1,
    )
    setting = ApplicationSetting(setting_key="test-default")

    db_session.add_all([msg, summary, doc, setting])
    db_session.commit()
    db_session.refresh(doc)

    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        content="HEITS delivers full-stack web and AI solutions.",
        token_count=9,
    )
    db_session.add(chunk)
    db_session.commit()

    db_session.refresh(conversation)
    assert len(conversation.messages) == 1
    assert conversation.summary is not None
    assert conversation.summary.summary_text.startswith("Customer asked")
    assert len(doc.chunks) == 1


def test_database_connection_error_handling(monkeypatch):
    # Case 1: Unconfigured DATABASE_URL
    monkeypatch.setattr(db_module.settings, "DATABASE_URL", None)
    monkeypatch.setattr(db_module, "engine", None)
    status_unconfigured = db_module.check_database_connection()
    assert status_unconfigured["configured"] is False
    assert status_unconfigured["connected"] is False
    assert status_unconfigured["status"] == "not_configured"

    # Case 2: Configured URL pointing to unreachable PostgreSQL port (no credential leakage)
    bad_url = "postgresql+psycopg://postgres:secret_pass@127.0.0.1:59999/nonexistent"
    bad_engine = create_engine(bad_url, connect_args={"connect_timeout": 1})
    monkeypatch.setattr(db_module.settings, "DATABASE_URL", bad_url)
    monkeypatch.setattr(db_module, "engine", bad_engine)

    status_unreachable = db_module.check_database_connection()
    assert status_unreachable["configured"] is True
    assert status_unreachable["connected"] is False
    assert status_unreachable["status"] == "unreachable"
    assert "secret_pass" not in status_unreachable["detail"]
    bad_engine.dispose()


def test_health_endpoint_reflects_database_status(monkeypatch):
    # Unconfigured DB -> degraded, connected: False
    monkeypatch.setattr(db_module.settings, "DATABASE_URL", None)
    monkeypatch.setattr(db_module, "engine", None)
    client = TestClient(app)
    res_unconfigured = client.get("/api/v1/health")
    assert res_unconfigured.status_code == 200
    body = res_unconfigured.json()
    assert body["status"] == "degraded"
    assert body["database"]["connected"] is False

    # DB endpoints must return 503 when DB is not configured
    monkeypatch.setattr(db_module, "SessionLocal", None)
    res_503 = client.get("/api/v1/customers")
    assert res_503.status_code == 503
    assert res_503.json()["error"]["code"] == "DATABASE_NOT_CONFIGURED"


def test_health_endpoint_when_database_connected(monkeypatch, test_db_engine):
    monkeypatch.setattr(db_module.settings, "DATABASE_URL", "sqlite://")
    monkeypatch.setattr(db_module, "engine", test_db_engine)
    client = TestClient(app)
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"]["connected"] is True


def test_customer_crud_endpoints(api_client: TestClient):
    # Create
    create_res = api_client.post(
        "/api/v1/customers",
        json={
            "external_id": "CUST-CRUD-101",
            "name": "Priya Nair",
            "phone": "+91 98400 00289",
            "email": "priya@example.com",
            "customer_type": "New Customer",
            "enquiry_category": "Web Development Services",
            "preferred_language": "English",
        },
    )
    assert create_res.status_code == 201
    created = create_res.json()
    customer_id = created["id"]
    assert created["name"] == "Priya Nair"

    # Duplicate email conflict -> 409
    dup_res = api_client.post(
        "/api/v1/customers",
        json={"name": "Duplicate", "email": "priya@example.com"},
    )
    assert dup_res.status_code == 409

    # List + search
    list_res = api_client.get("/api/v1/customers?search=Priya")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1
    assert list_res.json()["items"][0]["id"] == customer_id

    # Get by ID
    get_res = api_client.get(f"/api/v1/customers/{customer_id}")
    assert get_res.status_code == 200
    assert get_res.json()["external_id"] == "CUST-CRUD-101"

    # Update
    patch_res = api_client.patch(
        f"/api/v1/customers/{customer_id}",
        json={"customer_type": "Returning Customer", "preferred_language": "Telugu"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["customer_type"] == "Returning Customer"
    assert patch_res.json()["preferred_language"] == "Telugu"

    # Delete
    del_res = api_client.delete(f"/api/v1/customers/{customer_id}")
    assert del_res.status_code == 204

    # Confirm 404 after delete
    missing_res = api_client.get(f"/api/v1/customers/{customer_id}")
    assert missing_res.status_code == 404


def test_conversation_crud_endpoints(api_client: TestClient):
    # Creating conversation for nonexistent customer -> 404
    bad_conv = api_client.post(
        "/api/v1/conversations",
        json={"customer_id": str(uuid.uuid4())},
    )
    assert bad_conv.status_code == 404

    # Create customer first
    cust = api_client.post(
        "/api/v1/customers",
        json={"name": "Aarav Sharma", "enquiry_category": "Project Enquiries"},
    ).json()

    # Create active conversation
    conv_res = api_client.post(
        "/api/v1/conversations",
        json={
            "customer_id": cust["id"],
            "channel": "web_voice",
            "status": "active",
            "language": "English",
            "enquiry_category": "Project Enquiries",
        },
    )
    assert conv_res.status_code == 201
    conv_id = conv_res.json()["id"]

    # Add messages
    m1 = api_client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        json={"speaker": "customer", "content": "Hello, I have a project enquiry."},
    )
    m2 = api_client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        json={"speaker": "ai", "content": "Sure, tell me about your timeline."},
    )
    assert m1.status_code == 201
    assert m1.json()["sequence_number"] == 1
    assert m2.json()["sequence_number"] == 2

    # Upsert summary
    sum_res = api_client.put(
        f"/api/v1/conversations/{conv_id}/summary",
        json={
            "summary_text": "Discussed Q1 project scoping.",
            "resolution_status": "resolved",
            "sentiment": "positive",
        },
    )
    assert sum_res.status_code == 200
    assert sum_res.json()["summary_text"] == "Discussed Q1 project scoping."

    # Verify /live includes active conversation, /history does not yet
    assert api_client.get("/api/v1/conversations/live").json()["total"] == 1
    assert api_client.get("/api/v1/conversations/history").json()["total"] == 0

    # Update conversation to resolved
    upd = api_client.patch(
        f"/api/v1/conversations/{conv_id}",
        json={"status": "resolved", "duration_seconds": 185},
    )
    assert upd.status_code == 200
    assert upd.json()["duration_seconds"] == 185

    # Now /history includes it and /live does not
    assert api_client.get("/api/v1/conversations/live").json()["total"] == 0
    assert api_client.get("/api/v1/conversations/history").json()["total"] == 1

    # Detail endpoint includes messages + summary
    detail = api_client.get(f"/api/v1/conversations/{conv_id}")
    assert detail.status_code == 200
    detail_body = detail.json()
    assert len(detail_body["messages"]) == 2
    assert detail_body["summary"]["resolution_status"] == "resolved"

    # Delete conversation
    del_conv = api_client.delete(f"/api/v1/conversations/{conv_id}")
    assert del_conv.status_code == 204
    assert api_client.get(f"/api/v1/conversations/{conv_id}").status_code == 404


def test_settings_get_and_update(api_client: TestClient):
    res_get = api_client.get("/api/v1/settings")
    assert res_get.status_code == 200
    body = res_get.json()
    assert body["implemented"] is True
    assert body["settings"]["ai_model"] == "qwen2.5:3b"
    assert body["settings"]["stt_provider"] == "faster-whisper"
    assert body["settings"]["tts_provider"] == "piper"

    # Legacy cloud providers must be rejected
    bad_put = api_client.put(
        "/api/v1/settings",
        json={"stt_provider": "deepgram-nova-2", "tts_provider": "elevenlabs-flash"},
    )
    assert bad_put.status_code == 422

    res_put = api_client.put(
        "/api/v1/settings",
        json={"language": "Telugu", "tts_provider": "browser", "temperature": 0.6},
    )
    assert res_put.status_code == 200
    updated = res_put.json()["settings"]
    assert updated["language"] == "Telugu"
    assert updated["tts_provider"] == "browser"
    assert updated["temperature"] == 0.6


def test_knowledge_upload_list_and_delete(api_client: TestClient):
    import io
    from docx import Document as DocxDocument
    from reportlab.pdfgen import canvas

    # Unsupported file extension rejected
    bad_upload = api_client.post(
        "/api/v1/knowledge/upload",
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400
    assert bad_upload.json()["error"]["code"] == "INVALID_FILE_TYPE"

    # Build a real DOCX in memory
    docx_buf = io.BytesIO()
    docx_obj = DocxDocument()
    docx_obj.add_paragraph(
        "HEITS specializes in React.js web development, Python FastAPI backends, and enterprise AI voice assistants."
    )
    docx_obj.add_paragraph(
        "Standard SaaS MVP delivery takes 4 to 6 weeks with automated CI/CD."
    )
    docx_obj.save(docx_buf)
    docx_bytes = docx_buf.getvalue()

    upload_docx = api_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Services.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload_docx.status_code == 201
    docx_doc = upload_docx.json()
    assert docx_doc["file_type"] == "DOCX"
    assert docx_doc["processing_status"] == "indexed"
    assert docx_doc["chunk_count"] >= 1

    # Build a real PDF in memory
    pdf_buf = io.BytesIO()
    c = canvas.Canvas(pdf_buf)
    c.drawString(72, 720, "HEITS Support Contact: support@heits-demo.example Mon-Fri 9 AM to 7 PM IST.")
    c.save()
    pdf_bytes = pdf_buf.getvalue()

    upload_pdf = api_client.post(
        "/api/v1/knowledge/upload",
        files={"file": ("HEITS_Contact.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_pdf.status_code == 201
    pdf_doc = upload_pdf.json()
    assert pdf_doc["file_type"] == "PDF"
    assert pdf_doc["processing_status"] == "indexed"
    assert pdf_doc["chunk_count"] >= 1

    # Inspect extracted chunks endpoint
    chunks_res = api_client.get(f"/api/v1/knowledge/documents/{docx_doc['id']}/chunks")
    assert chunks_res.status_code == 200
    assert chunks_res.json()["total"] >= 1
    assert "React.js" in chunks_res.json()["items"][0]["content"]

    # RAG retrieval search
    rag_res = api_client.post(
        "/api/v1/knowledge/search",
        json={"query": "How long does FastAPI and React web MVP delivery take?", "top_k": 3},
    )
    assert rag_res.status_code == 200
    rag_body = rag_res.json()
    assert rag_body["total_chunks_searched"] >= 2
    assert len(rag_body["results"]) >= 1
    assert rag_body["results"][0]["document_name"] == "HEITS_Services.docx"

    # Reindex endpoint
    reindex_res = api_client.post(f"/api/v1/knowledge/documents/{pdf_doc['id']}/reindex")
    assert reindex_res.status_code == 200
    assert reindex_res.json()["processing_status"] == "indexed"

    # Delete both documents and confirm cascade deletes chunks
    assert api_client.delete(f"/api/v1/knowledge/documents/{docx_doc['id']}").status_code == 204
    assert api_client.delete(f"/api/v1/knowledge/documents/{pdf_doc['id']}").status_code == 204
    assert api_client.get("/api/v1/knowledge/documents").json()["total"] == 0
    assert (
        api_client.get("/api/v1/knowledge/search?q=HEITS").json()["total_chunks_searched"]
        == 0
    )


def test_dashboard_stats_and_analytics_aggregation(api_client: TestClient):
    # Empty database starts at 0
    empty_stats = api_client.get("/api/v1/dashboard/stats").json()["stats"]
    assert empty_stats["total_calls"] == 0

    cust = api_client.post("/api/v1/customers", json={"name": "Analytics User"}).json()
    c1 = api_client.post(
        "/api/v1/conversations",
        json={
            "customer_id": cust["id"],
            "status": "resolved",
            "duration_seconds": 120,
            "enquiry_category": "Web Development Services",
        },
    ).json()
    c2 = api_client.post(
        "/api/v1/conversations",
        json={
            "customer_id": cust["id"],
            "status": "active",
            "duration_seconds": 60,
            "enquiry_category": "AI & Software Solutions",
        },
    ).json()

    # Transfer c2 to human
    tr = api_client.post(f"/api/v1/conversations/{c2['id']}/transfer", json={"reason": "Complex"})
    assert tr.status_code == 200
    assert tr.json()["status"] == "transferred"

    stats = api_client.get("/api/v1/dashboard/stats").json()["stats"]
    assert stats["total_calls"] == 2
    assert stats["resolved_conversations"] == 1
    assert stats["avg_call_duration_seconds"] == 90.0
    assert stats["ai_resolution_rate"] == 50.0

    analytics = api_client.get("/api/v1/analytics?timeframe=weekly").json()["data"]
    assert analytics["summary"]["total_calls"] == 2
    assert analytics["summary"]["resolved_calls"] == 1
    assert analytics["summary"]["transferred_calls"] == 1
    assert len(analytics["categories"]) == 2


def test_voice_status_and_websocket_rag_session(
    api_client: TestClient, test_db_engine, monkeypatch
):
    from docx import Document as DocxDocument
    import io
    from app.api.routes import voice_ws as voice_ws_module
    from app.services import voice_orchestrator as voice_orch_module
    from app.services.memory_service import SessionMemoryService

    monkeypatch.setattr(voice_orch_module.settings, "LLM_PROVIDER", "rag_grounded_local")

    # 1. Verify /api/v1/voice/status
    status_res = api_client.get("/api/v1/voice/status")
    assert status_res.status_code == 200
    status_body = status_res.json()
    assert status_body["websocket_path"] == "/ws/voice"
    assert status_body["memory_backend"] in ("in_memory", "redis")

    # 2. Verify SessionMemoryService turn tracking
    mem = SessionMemoryService()
    mem.append_turn("test-conv-1", role="customer", content="Hello")
    mem.append_turn("test-conv-1", role="ai", content="Hi there")
    assert len(mem.get_history("test-conv-1")) == 2
    mem.clear("test-conv-1")
    assert mem.get_history("test-conv-1") == []

    # 3. Upload a DOCX so the WebSocket RAG orchestrator has real indexed knowledge
    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("HEITS AI supports English, Telugu, and Hindi voice workflows.")
    d.save(buf)
    up = api_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Languages.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    # 4. Wire WebSocket SessionLocal to the isolated test_db_engine
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_db_engine, class_=Session
    )
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)

    with api_client.websocket_connect("/ws/voice") as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        conv_id = started["conversation_id"]

        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

        ws.send_bytes(b"\x00\x01\x02\x03")
        ack = ws.receive_json()
        assert ack["type"] == "audio_ack"
        assert ack["bytes_received"] == 4

        ws.send_json({"type": "user_message", "text": "Which languages does HEITS AI support?"})
        proc_msg = ws.receive_json()
        assert proc_msg["type"] == "status"
        assert proc_msg["state"] == "processing"

        ai_msg = ws.receive_json()
        assert ai_msg["type"] == "ai_response"
        assert "Telugu" in ai_msg["text"]
        assert ai_msg["sources"][0]["document_name"] == "HEITS_Languages.docx"

        ws.send_json({"type": "end_session", "duration_seconds": 42})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"
        assert ended["status"] == "resolved"

    # 5. Verify conversation, messages, and summary persisted in DB
    detail = api_client.get(f"/api/v1/conversations/{conv_id}").json()
    assert detail["status"] == "resolved"
    assert detail["duration_seconds"] == 42
    assert len(detail["messages"]) == 2
    assert detail["summary"] is not None

    # Clean up uploaded document
    api_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


def test_gemini_rag_multilingual_error_handling_and_reopen(
    api_client: TestClient, test_db_engine, monkeypatch
):
    import io
    import httpx
    from docx import Document as DocxDocument
    from app.api.routes import voice_ws as voice_ws_module
    from app.services import tts_service as tts_module
    from app.services import voice_orchestrator as orch_module

    # Upload a DOCX document for RAG grounding
    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("HEITS delivers custom React.js web apps and Gemini AI voice assistants.")
    d.save(buf)
    up = api_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Gemini.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_db_engine, class_=Session
    )
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)

    # Mock httpx.AsyncClient used by _call_gemini
    captured_requests = []
    mock_mode = {"state": "ok"}

    class MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured_requests.append({"url": url, "headers": headers, "json": json})
            if mock_mode["state"] == "invalid_key":
                return httpx.Response(
                    400,
                    json={"error": {"message": "API_KEY_INVALID"}},
                )
            if mock_mode["state"] == "rate_limit":
                return httpx.Response(429, json={"error": {"message": "Rate limited"}})
            if mock_mode["state"] == "timeout":
                raise httpx.TimeoutException("Timed out")
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "HEITS builds React.js web apps and Gemini AI voice assistants."
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr(orch_module.httpx, "AsyncClient", MockAsyncClient)
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(orch_module.settings, "GEMINI_API_KEY", "test-fake-key-never-logged")
    monkeypatch.setattr(orch_module.settings, "GEMINI_MODEL", "gemini-2.5-flash")

    conv_id = None
    with api_client.websocket_connect("/ws/voice?language=English") as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["llm"]["provider"] == "gemini"
        conv_id = started["conversation_id"]

        # 1. Empty user message validation
        ws.send_json({"type": "user_message", "text": "   "})
        empty_err = ws.receive_json()
        assert empty_err["type"] == "error"
        assert empty_err["code"] == "EMPTY_AUDIO"

        # 2. Unsupported language error
        ws.send_json({"type": "set_language", "language": "Klingon"})
        lang_err = ws.receive_json()
        assert lang_err["type"] == "error"
        assert lang_err["code"] == "UNSUPPORTED_LANGUAGE"

        # 3. Valid multilingual switch (Telugu -> Hindi)
        ws.send_json({"type": "set_language", "language": "Telugu"})
        lang_ok = ws.receive_json()
        assert lang_ok["type"] == "language_updated"
        assert lang_ok["bcp47"] == "te-IN"

        # 4. Valid Gemini + RAG turn
        ws.send_json({"type": "user_message", "text": "What does HEITS build?", "language": "English"})
        assert ws.receive_json()["state"] == "processing"
        ai_res = ws.receive_json()
        assert ai_res["type"] == "ai_response"
        assert ai_res["mode"] == "gemini"
        assert ai_res["grounded"] is True
        assert "Gemini" in ai_res["text"]

        # Ensure key sent via header, NOT query param
        assert "test-fake-key" not in captured_requests[0]["url"]
        assert captured_requests[0]["headers"]["x-goog-api-key"] == "test-fake-key-never-logged"

        # 5. Interrupt control
        ws.send_json({"type": "interrupt"})
        assert ws.receive_json()["type"] == "interrupted"

        # 6. Invalid API key error handling (never leaks key)
        mock_mode["state"] = "invalid_key"
        ws.send_json({"type": "user_message", "text": "Follow up question"})
        assert ws.receive_json()["state"] == "processing"
        inv_err = ws.receive_json()
        assert inv_err["type"] == "error"
        assert inv_err["code"] == "INVALID_GEMINI_API_KEY"
        assert "test-fake-key" not in inv_err["message"]

        # 7. Rate limit & timeout handling
        mock_mode["state"] = "rate_limit"
        ws.send_json({"type": "user_message", "text": "Rate limit check"})
        assert ws.receive_json()["state"] == "processing"
        assert ws.receive_json()["code"] == "GEMINI_RATE_LIMITED"

        mock_mode["state"] = "timeout"
        ws.send_json({"type": "user_message", "text": "Timeout check"})
        assert ws.receive_json()["state"] == "processing"
        assert ws.receive_json()["code"] == "GEMINI_TIMEOUT"

        # End session cleanly
        mock_mode["state"] = "ok"
        ws.send_json({"type": "end_session", "duration_seconds": 35})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"
        assert "summary" in ended

    # 8. Reopen & continue existing conversation (context preserved)
    with api_client.websocket_connect(
        f"/ws/voice?conversation_id={conv_id}&language=Hindi"
    ) as ws_reopen:
        reopened = ws_reopen.receive_json()
        assert reopened["type"] == "session_started"
        assert reopened["resumed"] is True
        assert reopened["language"] == "Hindi"
        assert len(reopened["messages"]) >= 2

        ws_reopen.send_json({"type": "user_message", "text": "Can you repeat that in Hindi?"})
        assert ws_reopen.receive_json()["state"] == "processing"
        follow_up = ws_reopen.receive_json()
        assert follow_up["type"] == "ai_response"
        assert follow_up["language"] == "Hindi"
        # Verify prior history was passed to Gemini contents
        assert len(captured_requests[-1]["json"]["contents"]) >= 3

    # 9. Verify TTS endpoint (mocked edge_tts Communicate + unsupported language check)
    bad_tts = api_client.post(
        "/api/v1/voice/tts", json={"text": "Hello", "language": "Spanish"}
    )
    assert bad_tts.status_code == 400
    assert bad_tts.json()["error"]["code"] == "UNSUPPORTED_LANGUAGE"

    class MockCommunicate:
        def __init__(self, text, voice):
            self.text = text
            self.voice = voice

        async def stream(self):
            yield {"type": "audio", "data": b"ID3-FAKE-MP3-BYTES"}

    monkeypatch.setattr(tts_module.edge_tts, "Communicate", MockCommunicate)
    ok_tts = api_client.post(
        "/api/v1/voice/tts", json={"text": "నమస్కారం", "language": "Telugu"}
    )
    assert ok_tts.status_code == 200
    assert ok_tts.headers["content-type"].startswith("audio/mpeg")
    assert ok_tts.content == b"ID3-FAKE-MP3-BYTES"

    api_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"),
    reason="Live PostgreSQL server not configured (set TEST_POSTGRES_URL to verify live PostgreSQL).",
)
def test_live_postgresql_connection():
    pg_url = os.environ["TEST_POSTGRES_URL"]
    engine = create_engine(pg_url, pool_pre_ping=True, future=True)
    with engine.connect() as conn:
        result = conn.execute(db_module.text("SELECT 1")).scalar()
        assert result == 1
    engine.dispose()
