"""Tests for Settings normalization, unsupported provider rejection, and runtime status telemetry."""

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
from app.models import ApplicationSetting  # noqa: E402
from app.services import qdrant_service as qdrant_module  # noqa: E402
from app.services import settings_service as settings_svc_module  # noqa: E402
from app.services.telephony import exotel_provider as exotel_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def settings_env(tmp_path, monkeypatch):
    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant"))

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
    qdrant_module.reset_qdrant_client_cache()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_legacy_settings_row_auto_migrates_and_rejects_cloud_providers(settings_env):
    client, SessionFactory = settings_env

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

    res = client.get("/api/v1/settings")
    assert res.status_code == 200
    s = res.json()["settings"]
    assert s["ai_model"] == (settings_svc_module.app_config.GEMINI_MODEL or "gemini-2.5-flash")
    assert s["stt_provider"] == "sarvam-saaras-v4"
    assert s["tts_provider"] == "sarvam-bulbul-v4-flash"
    assert s["voice_profile"] == "sunny_en_social"

    for bad_payload in [
        {"ai_model": "gpt-4o-mini"},
        {"stt_provider": "deepgram-nova-2"},
        {"tts_provider": "elevenlabs-flash"},
        {"language": "Spanish"},
    ]:
        bad_res = client.put("/api/v1/settings", json=bad_payload)
        assert bad_res.status_code == 422


def test_runtime_status_truthfully_reports_sarvam_gemini_qdrant_and_postgres(
    settings_env, monkeypatch
):
    client, _SessionFactory = settings_env

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("HEITS runtime telemetry verifies PostgreSQL and Qdrant.")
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

    with monkeypatch.context() as mp:
        mp.setattr(settings_svc_module.app_config, "GEMINI_API_KEY", "")
        mp.setattr(settings_svc_module.app_config, "SARVAM_API_KEY", "")
        mp.setattr(exotel_module.settings, "EXOTEL_ACCOUNT_SID", None)
        mp.setattr(settings_svc_module.app_config, "REDIS_URL", None)

        rt_down = client.get("/api/v1/settings/runtime-status")
        assert rt_down.status_code == 200
        body_down = rt_down.json()

        assert body_down["llm"]["configured_provider"] == "gemini"
        assert body_down["llm"]["active_provider"] == "unavailable"
        assert body_down["llm"]["model"] == (settings_svc_module.app_config.GEMINI_MODEL or "gemini-2.5-flash")
        assert body_down["tts"]["active_provider"] == "browser"
        assert body_down["stt"]["configured_provider"] == "sarvam"
        assert body_down["stt"]["model"] == "saaras:v4"
        assert body_down["rag"]["vector_db"] == "Qdrant"
        assert body_down["rag"]["qdrant_connected"] is True
        assert body_down["rag"]["embedding_model"] == "gemini-embedding-2"
        assert body_down["rag"]["documents_count"] == 1
        assert body_down["rag"]["chunks_count"] >= 1
        assert body_down["memory"]["redis_active"] is False
        assert body_down["telephony"]["configured"] is False

    client.delete(f"/api/v1/knowledge/documents/{doc_id}")
