"""Phase 4 tests for local offline Piper neural TTS, lazy caching, multilingual voices, validation, and WS integration."""

import asyncio
import io
import json
import sys
import wave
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
from app.api.routes import voice_ws as voice_ws_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import tts_service as tts_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def tts_client(monkeypatch):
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
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def _assert_valid_wav_audio(wav_bytes: bytes) -> None:
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() > 8000
        assert wf.getnframes() > 500


def test_piper_model_discovery_and_security_no_paths_exposed(tts_client: TestClient):
    status_res = tts_client.get("/api/v1/voice/status")
    assert status_res.status_code == 200
    tts_meta = status_res.json()["tts"]
    assert tts_meta["provider"] == "piper"
    assert tts_meta["piper_ready"] is True
    assert tts_meta["local"] is True
    assert set(["English", "Telugu", "Hindi"]).issubset(set(tts_meta["piper_languages"]))

    voices_res = tts_client.get("/api/v1/voice/tts/piper/voices")
    assert voices_res.status_code == 200
    body = voices_res.json()
    assert body["piper_ready"] is True
    voice_ids = {v["voice_id"] for v in body["voices"]}
    assert {"en_US-lessac-medium", "en_US-amy-medium", "te_IN-padmavathi-medium", "hi_IN-rohan-medium"}.issubset(
        voice_ids
    )

    serialized = json.dumps(body)
    assert "onnx_path" not in serialized
    assert "json_path" not in serialized
    assert ":\\" not in serialized
    assert "/models/piper" not in serialized


def test_piper_lazy_loading_and_multilingual_synthesis(
    tts_client: TestClient, monkeypatch
):
    # Reset adapter cache in a clean instance on the service module for deterministic load verification
    fresh_adapter = tts_module.PiperTtsAdapter()
    monkeypatch.setattr(tts_module, "_piper_adapter", fresh_adapter)
    assert fresh_adapter.loaded_voice_ids() == []

    # 1. English synthesis with default & alternate voice (multi-model selection)
    res_en_1 = tts_client.post(
        "/api/v1/voice/tts/piper",
        json={
            "text": "Hello from HEITS AI Voice Assistant.",
            "language": "English",
            "voice_id": "en_US-lessac-medium",
        },
    )
    assert res_en_1.status_code == 200
    assert res_en_1.headers["content-type"].startswith("audio/wav")
    assert res_en_1.headers["x-tts-provider"] == "piper"
    assert res_en_1.headers["x-tts-voice-id"] == "en_US-lessac-medium"
    _assert_valid_wav_audio(res_en_1.content)
    assert "en_US-lessac-medium" in fresh_adapter.loaded_voice_ids()

    # Reuse already-loaded model cleanly
    loaded_obj_before = fresh_adapter._loaded_voices["en_US-lessac-medium"]
    res_en_repeat = tts_client.post(
        "/api/v1/voice/tts",
        json={
            "text": "Second request reuses cached model.",
            "language": "English",
            "voice_id": "en_US-lessac-medium",
            "provider": "piper",
        },
    )
    assert res_en_repeat.status_code == 200
    assert fresh_adapter._loaded_voices["en_US-lessac-medium"] is loaded_obj_before

    # Alternate English model (en_US-amy-medium)
    res_en_2 = tts_client.post(
        "/api/v1/voice/tts/piper",
        json={
            "text": "Testing second English neural voice.",
            "language": "English",
            "voice_id": "en_US-amy-medium",
        },
    )
    assert res_en_2.status_code == 200
    assert res_en_2.headers["x-tts-voice-id"] == "en_US-amy-medium"
    _assert_valid_wav_audio(res_en_2.content)

    # 2. Telugu neural synthesis
    res_te = tts_client.post(
        "/api/v1/voice/tts/piper",
        json={
            "text": "నమస్కారం, హీట్స్ ఏఐ వాయిస్ అసిస్టెంట్ కు స్వాగతం.",
            "language": "Telugu",
        },
    )
    assert res_te.status_code == 200
    assert res_te.headers["content-type"].startswith("audio/wav")
    assert res_te.headers["x-tts-voice-id"] == "te_IN-padmavathi-medium"
    _assert_valid_wav_audio(res_te.content)

    # 3. Hindi neural synthesis
    res_hi = tts_client.post(
        "/api/v1/voice/tts/piper",
        json={
            "text": "नमस्ते, हीट्स एआई वॉयस असिस्टेंट में आपका स्वागत है।",
            "language": "Hindi",
        },
    )
    assert res_hi.status_code == 200
    assert res_hi.headers["content-type"].startswith("audio/wav")
    assert res_hi.headers["x-tts-voice-id"] == "hi_IN-rohan-medium"
    _assert_valid_wav_audio(res_hi.content)


def test_piper_invalid_inputs_fallback_and_timeout(
    tts_client: TestClient, monkeypatch
):
    # Empty text rejected (FastAPI schema validation 422 or ValueError 400)
    res_empty = tts_client.post(
        "/api/v1/voice/tts/piper", json={"text": "   ", "language": "English"}
    )
    assert res_empty.status_code == 400
    assert res_empty.json()["error"]["code"] == "EMPTY_TTS_TEXT"

    # Unsupported language
    res_lang = tts_client.post(
        "/api/v1/voice/tts/piper", json={"text": "Bonjour", "language": "French"}
    )
    assert res_lang.status_code == 400
    assert res_lang.json()["error"]["code"] == "UNSUPPORTED_LANGUAGE"

    # Non-existent voice_id (and path-traversal attempt safely rejected as 404)
    res_missing_voice = tts_client.post(
        "/api/v1/voice/tts/piper",
        json={"text": "Hello", "language": "English", "voice_id": "../secret.onnx"},
    )
    assert res_missing_voice.status_code == 404
    assert res_missing_voice.json()["error"]["code"] == "PIPER_VOICE_NOT_FOUND"

    # Timeout handling -> 504 PIPER_TIMEOUT
    async def fake_wait_for(coro, timeout=None):
        coro.close()
        raise asyncio.TimeoutError()

    with monkeypatch.context() as mp:
        mp.setattr(tts_module.asyncio, "wait_for", fake_wait_for)
        res_timeout = tts_client.post(
            "/api/v1/voice/tts/piper", json={"text": "Timeout test", "language": "English"}
        )
        assert res_timeout.status_code == 504
        assert res_timeout.json()["error"]["code"] == "PIPER_TIMEOUT"

    # Unconfigured Piper directory triggers browser fallback cleanly in status & WS
    monkeypatch.setattr(tts_module.settings, "TTS_PROVIDER", "piper")
    monkeypatch.setattr(tts_module.settings, "PIPER_VOICE_MODELS_DIR", "")
    monkeypatch.setattr(tts_module.settings, "PIPER_VOICE_EN", None)
    monkeypatch.setattr(tts_module.settings, "PIPER_VOICE_TE", None)
    monkeypatch.setattr(tts_module.settings, "PIPER_VOICE_HI", None)

    fallback_status = tts_client.get("/api/v1/voice/status").json()["tts"]
    assert fallback_status["piper_ready"] is False
    assert fallback_status["provider"] == "browser"

    res_unconf = tts_client.post(
        "/api/v1/voice/tts/piper", json={"text": "Hello", "language": "English"}
    )
    assert res_unconf.status_code == 503
    assert res_unconf.json()["error"]["code"] == "PIPER_NOT_CONFIGURED"

    with tts_client.websocket_connect("/ws/voice?language=English&tts_provider=piper") as ws:
        started = ws.receive_json()
        assert started["tts"]["provider"] == "browser"
        ws.send_json({"type": "set_tts_provider", "provider": "piper"})
        upd = ws.receive_json()
        assert upd["type"] == "tts_provider_updated"
        assert upd["provider"] == "browser"
        assert upd["fallback"] is True


def test_ws_piper_provider_switching_and_status(tts_client: TestClient):
    with tts_client.websocket_connect("/ws/voice?language=English&tts_provider=piper") as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["tts"]["provider"] == "piper"
        assert started["tts"]["piper_ready"] is True

        ws.send_json({"type": "set_tts_provider", "provider": "browser"})
        ev1 = ws.receive_json()
        assert ev1 == {
            "type": "tts_provider_updated",
            "provider": "browser",
            "fallback": False,
        }

        ws.send_json({"type": "set_tts_provider", "provider": "piper"})
        ev2 = ws.receive_json()
        assert ev2 == {
            "type": "tts_provider_updated",
            "provider": "piper",
            "fallback": False,
        }
