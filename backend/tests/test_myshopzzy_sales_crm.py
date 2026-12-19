"""End-to-end tests for MyShopzzy AI Sales Calling Agent, RAG grounding, CRM extraction, and outbound/inbound flows."""

import io
import os
import sys
from pathlib import Path

from docx import Document as DocxDocument
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import qdrant_service as qdrant_module  # noqa: E402
from app.services import sales_crm_service as crm_mod  # noqa: E402
from app.services import voice_orchestrator as orch_mod  # noqa: E402
from app.services import sarvam_tts_service as tts_mod  # noqa: E402
from app.api.routes import voice_ws as voice_ws_mod  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def myshopzzy_client(tmp_path, monkeypatch):
    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant"))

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
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=engine, class_=Session
    )
    monkeypatch.setattr(voice_ws_mod, "SessionLocal", TestingSessionLocal)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()
    qdrant_module.reset_qdrant_client_cache()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_sales_crm_extraction_hot_warm_cold_and_callbacks():
    hot_insights = crm_mod.extract_sales_crm_insights([
        {"speaker": "ai", "content": "May I know what business you run?"},
        {"speaker": "customer", "content": "I sell 1 gram jewellery on Instagram and WhatsApp, around 80 products."},
        {"speaker": "customer", "content": "How much is the Pro plan and can you book a demo on Monday?"},
    ])
    assert hot_insights["business_type"] == "1 Gram Jewellery"
    assert "Instagram" in hot_insights["selling_channels"]
    assert "WhatsApp" in hot_insights["selling_channels"]
    assert hot_insights["interested_plan"] == "Pro"
    assert hot_insights["lead_status"] == "Hot"
    assert hot_insights["callback_requested"] is True
    assert hot_insights["callback_preferred_time"] == "Monday"
    assert hot_insights["call_outcome"] == "Demo Scheduled"

    warm_insights = crm_mod.extract_sales_crm_insights([
        {"speaker": "customer", "content": "We run a clothing store with offline POS billing and Shiprocket shipping."},
    ])
    assert warm_insights["business_type"] == "Clothing & Fashion"
    assert warm_insights["recommended_plan"] == "Advance"
    assert warm_insights["lead_status"] == "Warm"
    assert warm_insights["callback_requested"] is False

    cold_insights = crm_mod.extract_sales_crm_insights([
        {"speaker": "customer", "content": "Just looking, not interested right now."},
    ])
    assert cold_insights["lead_status"] == "Cold"


def test_outbound_greeting_sales_rag_crm_persistence_and_analytics(myshopzzy_client, monkeypatch):
    client, _SessionFactory = myshopzzy_client
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(tts_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("4. PRICING AND SUBSCRIPTION INFORMATION\nPro Plan is ₹1,999 per year. Advance Plan is ₹2,999 per year. International Plan is ₹9,599 per year.")
    d.add_paragraph("12. OBJECTION HANDLING\nObjection 8: Is there any guarantee of sales? MyShopzzy provides tools to create and manage your online store, without guaranteeing sales.")
    d.save(buf)
    up = client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "MyShopzzy_KB_Test.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    async def fake_stream(**kwargs):
        ctx = kwargs.get("context_text") or ""
        q = (kwargs.get("query") or "").lower()
        if "1,999" in ctx and "price" in q:
            yield "Our Pro Plan is ₹1,999 per year, Advance is ₹2,999 per year, and International is ₹9,599 per year. Would you like a demo?"
        else:
            yield "May I know what type of business you run and whether you sell offline or on Instagram?"

    async def fake_summary(**_kwargs):
        return "Hot lead selling 1 gram jewellery on Instagram; interested in Pro plan and Monday demo."

    async def fake_bulbul_ws(text_segments, *, voice_id=None, **_kwargs):
        async for _seg in text_segments:
            pass
        yield (b"\x10\x00" * 1600), "audio/pcm", voice_id or "sunny_en_social"

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", fake_stream)
    monkeypatch.setattr(orch_mod, "generate_gemini_chat", fake_summary)
    monkeypatch.setattr(voice_ws_mod, "stream_sarvam_tts_websocket", fake_bulbul_ws)

    cust_res = client.post(
        "/api/v1/customers",
        json={
            "name": "Ramesh Verma",
            "phone": "+91 98400 00142",
            "customer_type": "New Customer",
            "preferred_language": "English",
            "lead_status": "Warm",
        },
    )
    assert cust_res.status_code == 201
    customer_id = cust_res.json()["id"]

    with client.websocket_connect(
        f"/ws/voice?language=English&call_direction=outbound&customer_id={customer_id}&greet=1&stream=1"
    ) as ws:
        started = ws.receive_json()
        assert started["call_direction"] == "outbound"

        # Consume outbound greeting
        while True:
            ev = ws.receive_json()
            if ev.get("type") == "ai_response":
                assert "MyShopzzy" in ev["text"]
                assert "kavitha" in ev["text"].lower()
                assert "heits" not in ev["text"].lower()
            if ev.get("type") == "tts_stream_end":
                break

        # Turn 1: Business + pricing + demo request
        ws.send_json({
            "type": "user_message",
            "utterance_id": "sales-1",
            "text": "I run a 1 gram jewellery business on Instagram. What is your Pro plan price and can we schedule a demo on Monday?",
            "stream": True,
        })
        while True:
            ev = ws.receive_json()
            if ev.get("type") == "ai_response":
                assert "one thousand nine hundred" in ev["text"].lower() and "1,999" not in ev["text"]
            if ev.get("type") == "tts_stream_end":
                break

        ws.send_json({"type": "end_session", "duration_seconds": 35})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"
        assert ended["crm_insights"]["lead_status"] == "Hot"
        assert ended["crm_insights"]["recommended_plan"] == "Pro"

    # Verify Lead CRM record + filters + dashboard/analytics reflect Hot lead & callback
    hot_list = client.get("/api/v1/customers?lead_status=Hot&callback_requested=true").json()
    assert hot_list["total"] == 1
    lead = hot_list["items"][0]
    assert lead["business_type"] == "1 Gram Jewellery"
    assert lead["recommended_plan"] == "Pro"
    assert lead["callback_preferred_time"] == "Monday"

    stats = client.get("/api/v1/dashboard/stats").json()["stats"]
    assert stats["hot_leads"] == 1
    assert stats["callbacks_pending"] == 1
    assert stats["demos_scheduled"] == 1

    analytics = client.get("/api/v1/analytics?timeframe=weekly").json()["data"]
    assert analytics["lead_status_breakdown"]["Hot"] == 1
    assert analytics["callbacks_pending"] == 1

    client.delete(f"/api/v1/knowledge/documents/{doc_id}")
