"""Tests for Settings normalization, unsupported provider rejection, and runtime status telemetry."""

import io
import os
import sys
from pathlib import Path

from docx import Document as DocxDocument
import httpx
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
from app.models import ApplicationSetting  # noqa: E402
from app.services import ollama_service as ollama_module  # noqa: E402
from app.services import settings_service as settings_svc_module  # noqa: E402
from app.services import tts_service as tts_module  # noqa: E402
from app.services.telephony import exotel_provider as exotel_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def settings_env():
    pg_url = os.getenv("TEST_POSTGRES_URL")
    if pg_url:
        engine = create_engine(pg_url, pool_pre_ping=True, future=True)
    else:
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
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_legacy_settings_row_auto_migrates_and_rejects_cloud_providers(settings_env):
    client, SessionFactory = settings_env

    # Seed legacy placeholder strings directly into DB to simulate pre-fix PostgreSQL state
    with SessionFactory() as db:
        db.add(
            ApplicationSetting(
                setting_key="default",
                ai_model="gpt-4o-mini",
                stt_provider="deepgram-nova-2",
                tts_provider="elevenlabs-flash",
                voice_profile="aria-enterprise",
                language="English",
            )
        )
        db.commit()

    # GET /settings normalizes legacy values cleanly
    res = client.get("/api/v1/settings")
    assert res.status_code == 200
    s = res.json()["settings"]
    assert s["ai_model"] == "qwen2.5:3b"
    assert s["stt_provider"] == "faster-whisper"
    assert s["tts_provider"] == "piper"
    assert s["voice_profile"] == "en_US-lessac-medium"

    # Reject unsupported cloud providers on PUT /settings
    for bad_payload in [
        {"ai_model": "gpt-4o-mini"},
        {"stt_provider": "deepgram-nova-2"},
        {"tts_provider": "elevenlabs-flash"},
        {"language": "Spanish"},
    ]:
        bad_res = client.put("/api/v1/settings", json=bad_payload)
        assert bad_res.status_code == 422


def test_runtime_status_truthfully_reports_providers_fallback_rag_and_memory(
    settings_env, monkeypatch
):
    client, _SessionFactory = settings_env

    # Upload a real DOCX to verify PostgreSQL + BM25 document_chunks counts
    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("HEITS runtime telemetry verifies PostgreSQL document_chunks and BM25.")
    d.save(buf)
    up = client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "Runtime_Check.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    # 1. Mock Ollama unreachable + Piper unavailable -> verify honest Disconnected / Fallback Active
    class DownOllamaClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *args, **kwargs):
            raise httpx.ConnectError("Connection refused")

    with monkeypatch.context() as mp:
        mp.setattr(ollama_module.httpx, "AsyncClient", DownOllamaClient)
        mp.setattr(tts_module.settings, "PIPER_VOICE_MODELS_DIR", "")
        mp.setattr(tts_module.settings, "PIPER_VOICE_EN", None)
        mp.setattr(tts_module.settings, "PIPER_VOICE_TE", None)
        mp.setattr(tts_module.settings, "PIPER_VOICE_HI", None)
        mp.setattr(exotel_module.settings, "EXOTEL_ACCOUNT_SID", None)
        mp.setattr(settings_svc_module.app_config, "REDIS_URL", None)

        rt_down = client.get("/api/v1/settings/runtime-status")
        assert rt_down.status_code == 200
        body_down = rt_down.json()

        assert body_down["llm"]["configured_provider"] == "ollama"
        assert body_down["llm"]["active_provider"] == "unavailable"
        assert body_down["llm"]["status"] == "Disconnected"

        assert body_down["tts"]["configured_provider"] == "piper"
        assert body_down["tts"]["active_provider"] == "browser"
        assert body_down["tts"]["fallback_provider"] == "browser"
        assert body_down["tts"]["status"] == "Fallback Active"

        assert body_down["stt"]["configured_provider"] == "faster-whisper"
        assert body_down["stt"]["model"] == "small"
        assert body_down["stt"]["device"] == "CPU"
        assert body_down["stt"]["compute_type"] == "int8"

        assert body_down["rag"]["database"] == "PostgreSQL"
        assert body_down["rag"]["retrieval"] in ("Hybrid Vector + BM25", "BM25")
        assert body_down["rag"]["storage"] == "document_chunks"
        assert body_down["rag"]["documents_count"] == 1
        assert body_down["rag"]["chunks_count"] >= 1

        assert body_down["memory"]["redis_active"] is False
        assert body_down["memory"]["active_backend"] == "in_memory"
        assert body_down["telephony"]["configured"] is False

    # 2. Live check with real local Piper voices (and Ollama if live)
    rt_real = client.get("/api/v1/settings/runtime-status")
    assert rt_real.status_code == 200
    body_real = rt_real.json()
    assert body_real["tts"]["piper_ready"] is True
    assert body_real["tts"]["active_provider"] == "piper"
    voice_ids = {v["voice_id"] for v in body_real["tts"]["voices"]}
    assert {
        "en_US-lessac-medium",
        "en_US-amy-medium",
        "te_IN-padmavathi-medium",
        "hi_IN-rohan-medium",
    }.issubset(voice_ids)

    if os.getenv("TEST_LIVE_OLLAMA"):
        assert body_real["llm"]["reachable"] is True
        assert body_real["llm"]["model_available"] is True
        assert body_real["llm"]["active_provider"] == "ollama"
        assert body_real["llm"]["status"] == "Connected"

    client.delete(f"/api/v1/knowledge/documents/{doc_id}")
