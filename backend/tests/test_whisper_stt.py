"""Phase 2 tests for local faster-whisper STT, audio validation, WebSocket streaming, Ollama + RAG, and PostgreSQL persistence."""

import io
import os
import sys
import wave
from pathlib import Path

import httpx
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.api.routes import voice_ws as voice_ws_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import ollama_service as ollama_module  # noqa: E402
from app.services import voice_orchestrator as orch_module  # noqa: E402
from app.services import whisper_stt_service as stt_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


def _make_pcm_wav(duration_seconds: float, amplitude: int = 0, sample_rate: int = 16000) -> bytes:
    """Create an in-memory 16-bit mono WAV for silence / short-audio tests."""
    num_samples = int(duration_seconds * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if amplitude == 0:
            wf.writeframes(b"\x00\x00" * num_samples)
        else:
            sample = int(amplitude).to_bytes(2, byteorder="little", signed=True)
            wf.writeframes(sample * num_samples)
    return buf.getvalue()


@pytest.fixture()
def whisper_test_engine():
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
def whisper_client(whisper_test_engine, monkeypatch):
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=whisper_test_engine, class_=Session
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


def test_whisper_audio_validation_errors(whisper_client: TestClient, monkeypatch):
    # 1. Empty upload via REST
    res_empty = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("empty.wav", b"", "audio/wav")},
        data={"language": "English"},
    )
    assert res_empty.status_code == 400
    assert res_empty.json()["error"]["code"] == "EMPTY_AUDIO"

    # 2. Invalid / corrupt audio format
    res_bad = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("corrupt.webm", b"not-a-valid-audio-stream", "audio/webm")},
        data={"language": "English"},
    )
    assert res_bad.status_code == 400
    assert res_bad.json()["error"]["code"] == "INVALID_AUDIO_FORMAT"

    # 3. Audio too short (< 0.35s)
    short_wav = _make_pcm_wav(duration_seconds=0.1, amplitude=2000)
    res_short = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("short.wav", short_wav, "audio/wav")},
        data={"language": "English"},
    )
    assert res_short.status_code == 400
    assert res_short.json()["error"]["code"] == "AUDIO_TOO_SHORT"

    # 4. Pure silence WAV (RMS below threshold)
    silent_wav = _make_pcm_wav(duration_seconds=1.0, amplitude=0)
    res_silent = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("silent.wav", silent_wav, "audio/wav")},
        data={"language": "English"},
    )
    assert res_silent.status_code == 400
    assert res_silent.json()["error"]["code"] == "EMPTY_SPEECH"

    # 5. Unsupported language
    res_lang = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("sample.wav", silent_wav, "audio/wav")},
        data={"language": "French"},
    )
    assert res_lang.status_code == 400
    assert res_lang.json()["error"]["code"] == "UNSUPPORTED_LANGUAGE"

    # 6. Oversized payload (413)
    monkeypatch.setattr(stt_module.settings, "WHISPER_MAX_AUDIO_BYTES", 100)
    res_big = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("big.wav", silent_wav, "audio/wav")},
        data={"language": "English"},
    )
    assert res_big.status_code == 413
    assert res_big.json()["error"]["code"] == "AUDIO_TOO_LARGE"


def test_whisper_real_speech_accuracy_wav_and_webm(whisper_client: TestClient):
    status_res = whisper_client.get("/api/v1/voice/status")
    assert status_res.status_code == 200
    stt_info = status_res.json()["stt"]
    assert stt_info["provider"] == "faster-whisper"
    assert stt_info["local"] is True
    assert "English" in stt_info["supported_languages"]

    # WAV English sample: "What are HEITS office support hours?"
    wav_bytes = (FIXTURES_DIR / "sample_heits_hours.wav").read_bytes()
    res_wav = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("sample_heits_hours.wav", wav_bytes, "audio/wav")},
        data={"language": "English"},
    )
    assert res_wav.status_code == 200
    body_wav = res_wav.json()
    assert body_wav["language"] == "English"
    assert body_wav["duration_seconds"] >= 1.0
    assert "support hours" in body_wav["text"].lower()

    # Opus WebM sample: "What is the warranty period for HEITS enterprise deployments?"
    webm_bytes = (FIXTURES_DIR / "sample_heits_warranty.webm").read_bytes()
    res_webm = whisper_client.post(
        "/api/v1/voice/transcribe",
        files={"audio": ("sample_heits_warranty.webm", webm_bytes, "audio/webm")},
        data={"language": "English"},
    )
    assert res_webm.status_code == 200
    body_webm = res_webm.json()
    assert "warranty" in body_webm["text"].lower()
    assert "enterprise" in body_webm["text"].lower()


def test_ws_binary_audio_silence_and_rag_persistence(
    whisper_client: TestClient, monkeypatch
):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    # Upload a grounded DOCX document
    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph(
        "HEITS office support hours are Monday to Friday from 9:30 AM to 6:30 PM IST."
    )
    doc.save(buf)
    up = whisper_client.post(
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

    class MockOllamaClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None, **kwargs):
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

    wav_bytes = (FIXTURES_DIR / "sample_heits_hours.wav").read_bytes()
    silent_wav = _make_pcm_wav(duration_seconds=1.0, amplitude=0)

    with whisper_client.websocket_connect("/ws/voice?language=English") as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["stt"]["provider"] == "faster-whisper"
        conv_id = started["conversation_id"]

        # 1. Recoverable silence check over WebSocket keeps session listening
        ws.send_json({"type": "audio_start", "language": "English"})
        assert ws.receive_json()["state"] == "listening"
        ws.send_bytes(silent_wav)
        assert ws.receive_json()["type"] == "audio_ack"
        ws.send_json({"type": "audio_end", "language": "English"})
        assert ws.receive_json()["state"] == "transcribing"
        err_silent = ws.receive_json()
        assert err_silent["type"] == "error"
        assert err_silent["code"] == "EMPTY_SPEECH"
        assert err_silent["recoverable"] is True
        assert err_silent["state"] == "listening"

        # 2. Real chunked spoken audio -> faster-whisper -> RAG + Ollama -> DB
        ws.send_json({"type": "audio_start", "language": "English"})
        assert ws.receive_json()["state"] == "listening"

        chunk_size = 8192
        for i in range(0, len(wav_bytes), chunk_size):
            ws.send_bytes(wav_bytes[i : i + chunk_size])
            ack = ws.receive_json()
            assert ack["type"] == "audio_ack"
            assert ack["buffered_bytes"] > 0

        ws.send_json({"type": "audio_end", "language": "English"})
        assert ws.receive_json()["state"] == "transcribing"

        transcript_ev = ws.receive_json()
        assert transcript_ev["type"] == "transcription"
        assert "support hours" in transcript_ev["text"].lower()

        assert ws.receive_json()["state"] == "processing"

        ai_res = ws.receive_json()
        assert ai_res["type"] == "ai_response"
        assert ai_res["mode"] == "ollama"
        assert ai_res["grounded"] is True
        assert "9:30 AM" in ai_res["text"]

        ws.send_json({"type": "end_session", "duration_seconds": 8})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"

    # Verify PostgreSQL / DB persisted transcript, AI response, and summary
    detail = whisper_client.get(f"/api/v1/conversations/{conv_id}").json()
    assert detail["status"] == "resolved"
    assert len(detail["messages"]) == 2
    assert "support hours" in detail["messages"][0]["content"].lower()
    assert detail["messages"][1]["speaker"] == "ai"

    whisper_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


@pytest.mark.skipif(
    not os.getenv("TEST_LIVE_OLLAMA"),
    reason="Set TEST_LIVE_OLLAMA=1 when Ollama + qwen2.5:3b are running locally.",
)
def test_live_whisper_webm_to_ollama_qwen25_3b_rag_postgres(
    whisper_client: TestClient, monkeypatch
):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph(
        "HEITS AI Voice Assistant warranty period is 24 months for enterprise deployments."
    )
    doc.save(buf)
    up = whisper_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Warranty.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    webm_bytes = (FIXTURES_DIR / "sample_heits_warranty.webm").read_bytes()

    with whisper_client.websocket_connect("/ws/voice?language=English") as ws:
        started = ws.receive_json()
        conv_id = started["conversation_id"]

        ws.send_json({"type": "audio_start", "language": "English"})
        assert ws.receive_json()["state"] == "listening"
        ws.send_bytes(webm_bytes)
        assert ws.receive_json()["type"] == "audio_ack"
        ws.send_json({"type": "audio_end", "language": "English"})

        assert ws.receive_json()["state"] == "transcribing"
        tr = ws.receive_json()
        assert tr["type"] == "transcription"
        assert "warranty" in tr["text"].lower()

        assert ws.receive_json()["state"] == "processing"
        ai_res = ws.receive_json()
        assert ai_res["type"] == "ai_response"
        assert ai_res["mode"] == "ollama"
        assert ai_res["grounded"] is True
        assert "24" in ai_res["text"]

        ws.send_json({"type": "end_session", "duration_seconds": 5})
        assert ws.receive_json()["type"] == "session_ended"

    detail = whisper_client.get(f"/api/v1/conversations/{conv_id}").json()
    assert len(detail["messages"]) == 2
    assert "warranty" in detail["messages"][0]["content"].lower()
    assert "24" in detail["messages"][1]["content"]

    whisper_client.delete(f"/api/v1/knowledge/documents/{doc_id}")
