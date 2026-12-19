"""Comprehensive tests for Exotel incoming calls, audio conversion, WebSocket, RAG & Gemini."""

import base64
import io
import os
import sys
from pathlib import Path

import httpx
import numpy as np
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
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import call_orchestrator as call_orch_module  # noqa: E402
from app.services import voice_orchestrator as voice_orch_module  # noqa: E402
from app.services.telephony import call_audio_service as audio_svc  # noqa: E402
from app.services.telephony import exotel_provider as exotel_module  # noqa: E402
from app.services.telephony import stt_service as stt_module  # noqa: E402
from app.websocket import call_ws as call_ws_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def call_test_engine():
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
def call_client(call_test_engine, monkeypatch):
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=call_test_engine, class_=Session
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(call_ws_module, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client

    app.dependency_overrides.clear()


def _make_speech_pcm(duration_ms: int = 600, sample_rate: int = 8000, amplitude: int = 4000) -> bytes:
    """Generate a synthetic 440Hz sine wave 16-bit mono PCM signal above VAD RMS threshold."""
    num_samples = int(sample_rate * (duration_ms / 1000.0))
    t = np.arange(num_samples) / float(sample_rate)
    samples = (amplitude * np.sin(2 * np.pi * 440.0 * t)).astype("<i2")
    return samples.tobytes()


def _make_silence_pcm(duration_ms: int = 750, sample_rate: int = 8000) -> bytes:
    num_samples = int(sample_rate * (duration_ms / 1000.0))
    return b"\x00\x00" * num_samples


def test_exotel_status_unconfigured_startup(call_client: TestClient, monkeypatch):
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_ACCOUNT_SID", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_KEY", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_TOKEN", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_VIRTUAL_NUMBER", None)

    res = call_client.get("/api/v1/calls/status")
    assert res.status_code == 200
    body = res.json()
    assert body["configured"] is False
    assert "EXOTEL_ACCOUNT_SID" in body["missing_fields"]
    assert len(body["setup_instructions"]) > 0


def test_audio_format_conversion_and_exotel_chunk_alignment(monkeypatch):
    pcm = _make_speech_pcm(duration_ms=500, sample_rate=8000)
    wav_bytes = audio_svc.pcm_to_wav_bytes(pcm, sample_rate=8000)
    assert wav_bytes[:4] == b"RIFF"
    assert audio_svc.pcm_rms_energy(pcm) > 500.0

    # Test strict Exotel 320-byte alignment and >= 3,200 / <= 100,000 byte bounds
    chunks = audio_svc.chunk_pcm_for_exotel(pcm, chunk_size=3500)
    assert len(chunks) >= 2
    for ch in chunks:
        assert 3200 <= len(ch) <= 100000
        assert len(ch) % 320 == 0

    # Test MP3 -> 8kHz PCM conversion using mocked miniaudio decoded object
    class FakeDecoded:
        sample_rate = 24000
        samples = np.array([1000, -1000] * 1200, dtype=np.int16)

    monkeypatch.setattr(audio_svc.miniaudio, "decode", lambda *args, **kwargs: FakeDecoded())
    converted = audio_svc.mp3_to_exotel_pcm(b"FAKE-MP3", target_sample_rate=8000)
    assert len(converted) > 0
    assert len(converted) % 2 == 0


def test_incoming_webhook_auth_validation_and_idempotency(
    call_client: TestClient, monkeypatch
):
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_ACCOUNT_SID", "heits_sid")
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_KEY", "exo_key")
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_TOKEN", "exo_secret")
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_WEBHOOK_TOKEN", "shared_tok")
    monkeypatch.setattr(
        exotel_module.settings, "EXOTEL_PUBLIC_BASE_URL", "https://voice.heits.example"
    )

    # 1. Invalid credentials rejected (401)
    bad_auth = call_client.get(
        "/api/v1/telephony/exotel/voicebot?CallSid=CA1&From=%2B919800000001&To=%2B918040000000&Direction=incoming&token=wrong"
    )
    assert bad_auth.status_code == 401
    assert bad_auth.json()["error"]["code"] == "TELEPHONY_AUTH_FAILED"

    # 2. Missing CallSid rejected (400)
    missing_sid = call_client.get(
        "/api/v1/telephony/exotel/voicebot?From=%2B919800000001&Direction=incoming&token=shared_tok"
    )
    assert missing_sid.status_code == 400

    # 3. Outbound direction rejected (incoming only)
    outbound = call_client.get(
        "/api/v1/telephony/exotel/voicebot?CallSid=CA2&From=%2B919800000001&Direction=outbound-dial&token=shared_tok"
    )
    assert outbound.status_code == 400

    # 4. Valid incoming webhook returns wss:// URL and registers CallSession
    valid_url = (
        "/api/v1/telephony/exotel/voicebot?"
        "CallSid=CA_INC_100&CallFrom=%2B919840000111&CallTo=%2B918047000222"
        "&Direction=incoming&token=shared_tok"
    )
    res1 = call_client.get(valid_url)
    assert res1.status_code == 200
    assert res1.json()["url"].startswith("wss://exo_key:exo_secret@voice.heits.example/ws/exotel/media")

    # 5. Duplicate incoming webhook is idempotent (still 1 call record)
    res2 = call_client.get(valid_url)
    assert res2.status_code == 200
    calls_list = call_client.get("/api/v1/calls").json()
    assert calls_list["total"] == 1
    call_id = calls_list["items"][0]["id"]

    # 6. Duplicate status callbacks stay idempotent & do not downgrade completed call
    st1 = call_client.post(
        "/api/v1/telephony/exotel/status?token=shared_tok",
        data={"CallSid": "CA_INC_100", "CallStatus": "completed", "Duration": "65"},
    )
    assert st1.status_code == 200
    assert st1.json()["call_status"] == "completed"

    st_dup = call_client.post(
        "/api/v1/telephony/exotel/status?token=shared_tok",
        data={"CallSid": "CA_INC_100", "CallStatus": "ringing", "Duration": "10"},
    )
    assert st_dup.status_code == 200
    assert st_dup.json()["call_status"] == "completed"

    detail = call_client.get(f"/api/v1/calls/{call_id}").json()
    assert detail["duration_seconds"] == 65


def test_exotel_websocket_invalid_auth_rejected(call_client: TestClient, monkeypatch):
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_WEBHOOK_TOKEN", "strict_secret")
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_KEY", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_TOKEN", None)

    with pytest.raises(Exception):
        with call_client.websocket_connect("/ws/exotel/media?token=bad_token"):
            pass


def test_exotel_end_to_end_call_rag_gemini_multilingual_and_disconnect(
    call_client: TestClient, monkeypatch
):
    # Disable auth requirement for local stream flow test
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_KEY", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_TOKEN", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_WEBHOOK_TOKEN", None)

    # 1. Upload DOCX to RAG Knowledge Base
    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph(
        "HEITS support hours are Monday to Friday 9 AM to 7 PM IST and MVP delivery takes 4 weeks."
    )
    d.save(buf)
    up = call_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Telephone_KB.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    # 2. Mock server-side STT, Gemini LLM, and TTS -> 8kHz PCM chunks
    stt_calls = []

    async def fake_transcribe(pcm_bytes, *, sample_rate=8000, language="English"):
        stt_calls.append({"bytes": len(pcm_bytes), "language": language})
        if language == "Telugu":
            return "HEITS MVP డెలివరీ ఎంత సమయం పడుతుంది?"
        return "What are HEITS support hours?"

    monkeypatch.setattr(call_ws_module, "transcribe_telephone_pcm", fake_transcribe)

    async def fake_call_gemini(**kwargs):
        if "Telugu" in kwargs["system_prompt"]:
            return "HEITS MVP డెలివరీకి నాలుగు వారాల సమయం పడుతుంది."
        return "Hello! I am the HEITS AI assistant. Our support hours are Monday to Friday, 9 AM to 7 PM IST."

    monkeypatch.setattr(voice_orch_module, "generate_gemini_chat", fake_call_gemini)
    monkeypatch.setattr(voice_orch_module.settings, "GEMINI_API_KEY", "test-gemini-key")

    async def fake_synth_chunks(text, *, language="English", target_sample_rate=8000):
        pcm = _make_speech_pcm(duration_ms=250, sample_rate=target_sample_rate)
        aligned = audio_svc.chunk_pcm_for_exotel(pcm)
        return [audio_svc.encode_pcm_base64(c) for c in aligned]

    monkeypatch.setattr(call_ws_module, "synthesize_exotel_chunks", fake_synth_chunks)

    # 3. Connect Exotel WebSocket stream
    with call_client.websocket_connect("/ws/exotel/media?sample-rate=8000") as ws:
        ws.send_json({"event": "connected"})
        ws.send_json(
            {
                "event": "start",
                "sequence_number": 1,
                "stream_sid": "MZ_STREAM_100",
                "start": {
                    "stream_sid": "MZ_STREAM_100",
                    "call_sid": "CA_LIVE_TEST_01",
                    "from": "+919840099887",
                    "to": "+918047000111",
                    "direction": "inbound",
                    "media_format": {"encoding": "raw", "sample_rate": 8000},
                },
            }
        )

        # Expect greeting media + mark events
        greeting_media = ws.receive_json()
        assert greeting_media["event"] == "media"
        assert greeting_media["stream_sid"] == "MZ_STREAM_100"
        greeting_pcm = base64.b64decode(greeting_media["media"]["payload"])
        assert len(greeting_pcm) >= 3200
        assert len(greeting_pcm) % 320 == 0

        greeting_mark = ws.receive_json()
        assert greeting_mark["event"] == "mark"
        assert greeting_mark["mark"]["name"] == "greeting"

        # Acknowledge mark so bot stops speaking state
        ws.send_json(
            {"event": "mark", "stream_sid": "MZ_STREAM_100", "mark": {"name": "greeting"}}
        )

        # Send incoming caller audio (speech followed by silence to trigger VAD flush)
        speech_b64 = base64.b64encode(_make_speech_pcm(duration_ms=450)).decode("ascii")
        silence_b64 = base64.b64encode(_make_silence_pcm(duration_ms=700)).decode("ascii")
        ws.send_json(
            {"event": "media", "stream_sid": "MZ_STREAM_100", "media": {"payload": speech_b64}}
        )
        ws.send_json(
            {"event": "media", "stream_sid": "MZ_STREAM_100", "media": {"payload": silence_b64}}
        )

        reply_media = ws.receive_json()
        assert reply_media["event"] == "media"
        reply_mark = ws.receive_json()
        assert reply_mark["event"] == "mark"
        assert reply_mark["mark"]["name"] == "turn-1"

        # Switch language mid-call to Telugu via DTMF '2' and send another utterance
        ws.send_json(
            {"event": "mark", "stream_sid": "MZ_STREAM_100", "mark": {"name": "turn-1"}}
        )
        ws.send_json(
            {"event": "dtmf", "stream_sid": "MZ_STREAM_100", "dtmf": {"digit": "2"}}
        )
        ws.send_json(
            {"event": "media", "stream_sid": "MZ_STREAM_100", "media": {"payload": speech_b64}}
        )
        ws.send_json(
            {"event": "media", "stream_sid": "MZ_STREAM_100", "media": {"payload": silence_b64}}
        )

        te_media = ws.receive_json()
        assert te_media["event"] == "media"
        te_mark = ws.receive_json()
        assert te_mark["event"] == "mark"

        # End call
        ws.send_json(
            {
                "event": "stop",
                "stream_sid": "MZ_STREAM_100",
                "stop": {"call_sid": "CA_LIVE_TEST_01", "reason": "caller_hangup"},
            }
        )

    assert len(stt_calls) == 2
    assert stt_calls[1]["language"] == "Telugu"

    # 4. Verify PostgreSQL CallSession, Transcripts, and Summary persisted
    calls_res = call_client.get("/api/v1/calls").json()
    assert calls_res["stats"]["total_incoming_calls"] == 1
    assert calls_res["stats"]["completed_calls"] == 1
    call_row = calls_res["items"][0]
    call_id = call_row["id"]
    assert call_row["caller_number"] == "+919840099887"
    assert call_row["selected_language"] == "Telugu"

    tr_res = call_client.get(f"/api/v1/calls/{call_id}/transcript").json()
    assert tr_res["total"] >= 4
    speakers = [t["speaker"] for t in tr_res["items"]]
    assert "customer" in speakers and "ai" in speakers

    sum_res = call_client.get(f"/api/v1/calls/{call_id}/summary").json()
    assert sum_res["summary"] is not None
    assert sum_res["summary"]["resolution_status"] == "resolved"

    call_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


def test_stt_provider_connection_failure_handling(monkeypatch):
    from app.services import sarvam_stt_service as sarvam_stt_module
    monkeypatch.setattr(sarvam_stt_module.settings, "SARVAM_API_KEY", "")

    import asyncio

    with pytest.raises(stt_module.SpeechToTextError) as exc_info:
        asyncio.run(
            stt_module.transcribe_telephone_pcm(
                _make_speech_pcm(duration_ms=500), sample_rate=8000, language="English"
            )
        )
    assert exc_info.value.code == "SARVAM_API_KEY_MISSING"


def test_telephony_personas_pronunciation_normalization_and_echo_immune_vad():
    from app.services import sarvam_tts_service as tts_svc

    assert tts_svc.resolve_telephony_speaker("English") == "ishita_enhi_customer"
    assert tts_svc.resolve_telephony_speaker("Telugu") == "kavitha_te_conversation"
    assert tts_svc.resolve_telephony_speaker("Hindi") == "kavya_hi_conversational"

    normalized_en = call_orch_module.normalize_text_for_telephone_speech(
        "**MyShopzzy** POS & Shiprocket, SKU, Pro ₹1,999/yr:\n- Hours: 9 AM - 7 PM [MyShopzzy.docx · #0]",
        language="English",
    )
    assert "**" not in normalized_en
    assert "[MyShopzzy.docx" not in normalized_en
    assert "My-Shop-zee" in normalized_en
    assert "P-O-S" in normalized_en
    assert "Ship-Rocket" in normalized_en
    assert "One thousand nine hundred and ninety-nine rupees per year" in normalized_en
    assert "9 AM to 7 PM" in normalized_en
    assert " and " in normalized_en

    # 60Hz hum + DC offset is rejected cleanly as non-speech (no false barge-in or false trigger)
    sr = 8000
    t = np.arange(800) / float(sr)  # 100ms
    hum_pcm = (2200.0 + 1800.0 * np.sin(2 * np.pi * 60.0 * t)).astype("<i2").tobytes()
    hum_eval = audio_svc.analyze_pcm_speech_frame(hum_pcm, sample_rate=sr, noise_floor_rms=75.0)
    assert hum_eval["is_speech"] is False
    assert hum_eval["is_barge_in"] is False

    # Genuine vocal band speech (450Hz + 1200Hz formant mix) is detected cleanly
    vocal_pcm = (3500.0 * np.sin(2 * np.pi * 450.0 * t) + 1800.0 * np.sin(2 * np.pi * 1200.0 * t)).astype("<i2").tobytes()
    vocal_eval = audio_svc.analyze_pcm_speech_frame(vocal_pcm, sample_rate=sr, noise_floor_rms=75.0)
    assert vocal_eval["is_speech"] is True
    assert vocal_eval["is_barge_in"] is True


def test_exotel_barge_in_clears_playback_while_ignoring_hum_noise(call_client: TestClient, monkeypatch):
    import time

    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_KEY", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_TOKEN", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_WEBHOOK_TOKEN", None)

    async def fake_transcribe(pcm_bytes, *, sample_rate=8000, language="English"):
        return "Stop, tell me your pricing."

    async def fake_synth_chunks(text, *, language="English", target_sample_rate=8000):
        # Simulate 4 seconds of audio chunks so playback remains active while caller speaks
        pcm = _make_speech_pcm(duration_ms=4000, sample_rate=target_sample_rate, amplitude=2500)
        aligned = audio_svc.chunk_pcm_for_exotel(pcm)
        return [audio_svc.encode_pcm_base64(c) for c in aligned]

    async def fake_gemini(**_kwargs):
        return "Sure, pricing depends on project scope."

    monkeypatch.setattr(call_ws_module, "transcribe_telephone_pcm", fake_transcribe)
    monkeypatch.setattr(call_ws_module, "synthesize_exotel_chunks", fake_synth_chunks)
    monkeypatch.setattr(voice_orch_module, "generate_gemini_chat", fake_gemini)
    monkeypatch.setattr(voice_orch_module.settings, "GEMINI_API_KEY", "test-gemini-key")

    sr = 8000
    t_frame = np.arange(320) / float(sr)  # 40ms frame
    hum_b64 = base64.b64encode((2000.0 * np.sin(2 * np.pi * 60.0 * t_frame)).astype("<i2").tobytes()).decode("ascii")
    loud_speech_b64 = base64.b64encode(_make_speech_pcm(duration_ms=40, amplitude=4500)).decode("ascii")
    silence_b64 = base64.b64encode(_make_silence_pcm(duration_ms=550)).decode("ascii")

    with call_client.websocket_connect("/ws/exotel/media?sample-rate=8000") as ws:
        ws.send_json({"event": "connected"})
        ws.send_json({
            "event": "start",
            "stream_sid": "MZ_BARGE_01",
            "start": {"stream_sid": "MZ_BARGE_01", "call_sid": "CA_BARGE_01"},
        })

        # Receive initial greeting media frame
        ev0 = ws.receive_json()
        assert ev0["event"] == "media"

        # Wait past initial 220ms echo guard
        time.sleep(0.26)

        # Send 5 frames of 60Hz hum -> must NOT trigger clear / false interruption
        for _ in range(5):
            ws.send_json({"event": "media", "stream_sid": "MZ_BARGE_01", "media": {"payload": hum_b64}})

        # Now send 4 consecutive loud vocal frames -> MUST trigger genuine barge-in 'clear'
        for _ in range(4):
            ws.send_json({"event": "media", "stream_sid": "MZ_BARGE_01", "media": {"payload": loud_speech_b64}})

        seen_clear = False
        for _ in range(30):
            ev = ws.receive_json()
            if ev.get("event") == "clear":
                seen_clear = True
                break
        assert seen_clear is True

        # Flush interrupting utterance cleanly and verify turn-1 response plays
        ws.send_json({"event": "media", "stream_sid": "MZ_BARGE_01", "media": {"payload": silence_b64}})
        got_turn = False
        for _ in range(40):
            ev = ws.receive_json()
            if ev.get("event") == "mark" and ev.get("mark", {}).get("name") == "turn-1":
                got_turn = True
                break
        assert got_turn is True
        ws.send_json({"event": "stop", "stream_sid": "MZ_BARGE_01"})


def test_exotel_short_burst_ignored_while_sustained_vocal_interrupts(call_client: TestClient, monkeypatch):
    import time

    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_KEY", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_API_TOKEN", None)
    monkeypatch.setattr(exotel_module.settings, "EXOTEL_WEBHOOK_TOKEN", None)

    async def fake_synth_chunks(text, *, language="English", target_sample_rate=8000):
        pcm = _make_speech_pcm(duration_ms=3000, sample_rate=target_sample_rate, amplitude=2500)
        return [audio_svc.encode_pcm_base64(c) for c in audio_svc.chunk_pcm_for_exotel(pcm)]

    monkeypatch.setattr(call_ws_module, "synthesize_exotel_chunks", fake_synth_chunks)

    short_burst_b64 = base64.b64encode(_make_speech_pcm(duration_ms=20, amplitude=4500)).decode("ascii")
    with call_client.websocket_connect("/ws/exotel/media?sample-rate=8000") as ws:
        ws.send_json({"event": "connected"})
        ws.send_json({
            "event": "start",
            "stream_sid": "MZ_SHORT_01",
            "start": {"stream_sid": "MZ_SHORT_01", "call_sid": "CA_SHORT_01"},
        })
        ev0 = ws.receive_json()
        assert ev0["event"] == "media"
        time.sleep(0.28)
        # 4 short 20ms frames (=80ms total) must NOT trigger barge-in cancel
        for _ in range(4):
            ws.send_json({"event": "media", "stream_sid": "MZ_SHORT_01", "media": {"payload": short_burst_b64}})
        # Wait for greeting mark without seeing a premature 'clear'
        saw_clear = False
        saw_mark = False
        for _ in range(40):
            ev = ws.receive_json()
            if ev.get("event") == "clear":
                saw_clear = True
            if ev.get("event") == "mark":
                saw_mark = True
                break
        assert saw_clear is False
        assert saw_mark is True
        ws.send_json({"event": "stop", "stream_sid": "MZ_SHORT_01"})
