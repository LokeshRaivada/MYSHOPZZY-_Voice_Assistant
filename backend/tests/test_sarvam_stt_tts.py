"""Unit & integration tests for Sarvam Saaras v4 STT, keyterms, entity confirmation, and Bulbul v4 Flash TTS."""

import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models.customer import Customer  # noqa: E402
from app.services import sarvam_stt_service as stt_mod  # noqa: E402
from app.services import sarvam_tts_service as tts_mod  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def sarvam_client():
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


def test_contextual_keyterms_and_ambiguous_customer_detection(sarvam_client, tmp_path, monkeypatch):
    _client, SessionFactory = sarvam_client
    with SessionFactory() as db:
        db.add(Customer(name="Raivada Lokesh", customer_type="Returning Customer"))
        db.add(Customer(name="Venkatesh Naidu", customer_type="New Customer"))
        db.commit()

        # Product, plan, DB, and place keyterms are intentionally stripped to avoid STT hallucinations
        keyterms = stt_mod.collect_contextual_keyterms(db)
        assert stt_mod.DEFAULT_DOMAIN_KEYTERMS == []
        assert keyterms == []

        # Fuzzy customer name confirmation banner is disabled
        hint = stt_mod.detect_ambiguous_customer_name("Please pull details for Lokeshe", db)
        assert hint is None

        # Debug audio saver writes replayable WAV + metadata JSON
        monkeypatch.setenv("STT_DEBUG_AUDIO_DIR", str(tmp_path / "dbg_audio"))
        saved = stt_mod.save_debug_stt_turn(
            "call-123",
            2,
            b"\x00\x01" * 1600,
            audio_mime="audio/pcm",
            sample_rate=16000,
            transcript="మేము clothing business చేస్తున్నాం sir",
            stt_config={"model": "saaras:v4", "mode": "codemix", "keyterms": []},
            force=True,
        )
        assert saved and saved.endswith("call-123_2.wav")
        assert (tmp_path / "dbg_audio" / "call-123_2.wav").is_file()
        assert (tmp_path / "dbg_audio" / "call-123_2.json").is_file()


def test_sarvam_stt_endpoint_with_keyterms_and_errors(sarvam_client, monkeypatch):
    client, _SessionFactory = sarvam_client

    # Empty / missing audio rejected
    empty_res = client.post(
        "/api/v1/voice/transcribe",
        data={"language": "Auto"},
        files={"audio": ("empty.wav", b"12", "audio/wav")},
    )
    assert empty_res.status_code == 400

    # Mock AsyncSarvamAI for offline CI while verifying exact saaras:v4 + keyterms kwargs
    captured = {}

    class MockSpeechToText:
        async def transcribe(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                transcript="What are HEITS support hours in Anakapalle for Lokesh?",
                language_code="en-IN",
            )

    class MockSarvamClient:
        def __init__(self, **kwargs):
            self.speech_to_text = MockSpeechToText()

    monkeypatch.setattr(stt_mod, "AsyncSarvamAI", MockSarvamClient)
    monkeypatch.setattr(stt_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")

    wav_bytes = (FIXTURES_DIR / "sample_heits_hours.wav").read_bytes()
    res = client.post(
        "/api/v1/voice/transcribe",
        data={"language": "Auto"},
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["provider"] == "sarvam"
    assert body["model"] == "saaras:v4"
    assert body["language"] == "English"
    assert "Lokesh" in body["text"]
    assert captured["model"] == "saaras:v4"
    assert "keyterms" not in captured


def test_sarvam_tts_voices_and_synthesis(sarvam_client, monkeypatch):
    client, _SessionFactory = sarvam_client

    voices_res = client.get("/api/v1/voice/tts/voices")
    assert voices_res.status_code == 200
    voice_ids = {v["voice_id"] for v in voices_res.json()["voices"]}
    assert {"sunny_en_social", "tarun_te_narration", "tarun_hi_sales", "kavitha_te_conversation"}.issubset(voice_ids)

    import base64

    class MockTts:
        async def convert(self, **kwargs):
            return SimpleNamespace(audios=[base64.b64encode(b"ID3-SARVAM-MP3").decode("ascii")])

    class MockSarvamClient:
        def __init__(self, **kwargs):
            self.text_to_speech = MockTts()

    monkeypatch.setattr(tts_mod, "AsyncSarvamAI", MockSarvamClient)
    monkeypatch.setattr(tts_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")

    tts_res = client.post(
        "/api/v1/voice/tts",
        json={"text": "నమస్కారం", "language": "Telugu"},
    )
    assert tts_res.status_code == 200
    assert tts_res.headers["x-tts-provider"] == "sarvam"
    assert tts_res.content == b"ID3-SARVAM-MP3"


def test_prepare_for_speech_and_configurable_pace():
    prepared = tts_mod.prepare_for_speech(
        "**MyShopzzy** POS & Shiprocket, Shipmozo, GST 18%, UPI, SKU, Pro ₹1,999/yr — Book a demo! [KB.docx · #1]",
        language="English",
    )
    assert "**" not in prepared
    assert "[KB.docx" not in prepared
    assert " , " not in prepared
    assert "My-Shop-zee" in prepared
    assert "P-O-S" in prepared
    assert "G-S-T" in prepared
    assert "18 percent" in prepared
    assert "U-P-I" in prepared
    assert "S-K-U" in prepared
    assert "Ship-Rocket" in prepared
    assert "Ship-Mo-zo" in prepared
    assert "One thousand nine hundred and ninety-nine rupees per year" in prepared

    # Snake_case internal tokens like FAIL_CLONE must remain untouched
    assert tts_mod.prepare_for_speech("FAIL_CLONE fallback check.", language="English") == "FAIL_CLONE fallback check."

    # Configurable pace bounds match Sarvam Bulbul official range [0.5, 2.0] while keeping current production speaker unchanged
    assert tts_mod.resolve_configured_speech_pace(None, 0.4) == 0.5
    assert tts_mod.resolve_configured_speech_pace(None, 2.5) == 2.0
    assert tts_mod.resolve_sarvam_speaker("English") == "sunny_en_social"
