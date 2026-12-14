"""Dedicated tests for genuine interruptions, background noise rejection, echo immunity, short acknowledgements, and normal turn-taking."""

import asyncio
import base64
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.api.routes import voice_ws as voice_ws_mod  # noqa: F402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import sarvam_tts_service as tts_mod  # noqa: E402
from app.services import voice_orchestrator as orch_mod  # noqa: E402
from app.services.telephony import call_audio_service as audio_svc  # noqa: E402
from app.services.telephony import exotel_provider as exotel_mod  # noqa: E402
from app.websocket import call_ws as call_ws_mod  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


def _make_vocal_pcm(duration_ms: int = 40, sample_rate: int = 8000, amplitude: int = 4000) -> bytes:
    n = int(sample_rate * duration_ms / 1000.0)
    t = np.arange(n) / float(sample_rate)
    sig = amplitude * (0.7 * np.sin(2.0 * np.pi * 450.0 * t) + 0.3 * np.sin(2.0 * np.pi * 1150.0 * t))
    return np.clip(np.rint(sig), -32768, 32767).astype("<i2").tobytes()


def _make_impulse_noise_pcm(duration_ms: int = 40, sample_rate: int = 8000, amplitude: int = 6000) -> bytes:
    """Sub-vocal thump/bump dominated by 45Hz + DC/rumble (non-vocal ratio)."""
    n = int(sample_rate * duration_ms / 1000.0)
    t = np.arange(n) / float(sample_rate)
    sig = amplitude * (0.9 * np.sin(2.0 * np.pi * 45.0 * t) + 0.1 * np.sin(2.0 * np.pi * 3800.0 * t))
    return np.clip(np.rint(sig), -32768, 32767).astype("<i2").tobytes()


def _make_silence_pcm(duration_ms: int = 500, sample_rate: int = 8000) -> bytes:
    return b"\x00\x00" * int(sample_rate * duration_ms / 1000.0)


@pytest.fixture()
def interruption_env(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _conn_record):
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(voice_ws_mod, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(call_ws_mod, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_genuine_browser_ws_interruption_cancels_stale_audio_and_resumes_listening(
    interruption_env, monkeypatch
):
    client, _SessionLocal = interruption_env
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(tts_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")

    async def slow_then_fast_stream(**kwargs):
        q = (kwargs.get("query") or "").lower()
        if "slow" in q or "explain everything" in q:
            yield "Sure, let me explain everything in detail first. "
            await asyncio.sleep(0.45)
            yield "Second sentence that should be cancelled."
        else:
            yield "The Pro Plan is 1,999 rupees per year."

    async def fake_sarvam_tts(text, *, language="English", voice_id=None, **_kwargs):
        return tts_mod.SarvamTtsResult(
            audio_bytes=f"WAV-{text[:12]}".encode("utf-8"),
            media_type="audio/wav",
            provider="sarvam",
            voice_id=voice_id or "sunny_en_social",
            sample_rate=22050,
            latency_ms=4.0,
        )

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", slow_then_fast_stream)
    monkeypatch.setattr(voice_ws_mod, "synthesize_sarvam_tts", fake_sarvam_tts)

    with client.websocket_connect("/ws/voice?language=English&tts_provider=sarvam&stream=1") as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"

        # 1. Start slow response, then genuinely interrupt mid-stream
        ws.send_json({
            "type": "user_message",
            "utterance_id": "utt-slow-1",
            "text": "Tell me about MyShopzzy and explain everything",
            "language": "English",
            "stream": True,
        })

        got_first_chunk = False
        while not got_first_chunk:
            ev = ws.receive_json()
            if ev.get("type") == "tts_audio_chunk" and ev.get("utterance_id") == "utt-slow-1":
                got_first_chunk = True

        # Interrupt immediately
        ws.send_json({"type": "interrupt", "utterance_id": "utt-slow-1", "reason": "barge_in"})
        interrupted_ev = None
        while True:
            ev = ws.receive_json()
            if ev.get("type") == "interrupted":
                interrupted_ev = ev
                break
        assert interrupted_ev is not None
        assert interrupted_ev["state"] == "listening"
        assert interrupted_ev["utterance_id"] == "utt-slow-1"

        # 2. Immediately ask follow-up turn and assert zero stale utt-slow-1 chunks sneak in
        ws.send_json({
            "type": "user_message",
            "utterance_id": "utt-after-int",
            "text": "What is the Pro plan price?",
            "language": "English",
            "stream": True,
        })
        after_events = []
        while True:
            ev = ws.receive_json()
            after_events.append(ev)
            if ev.get("type") in {"tts_stream_end", "error"} and ev.get("utterance_id") == "utt-after-int":
                break

        stale_chunks = [
            e for e in after_events
            if e.get("utterance_id") == "utt-slow-1" and e.get("type") in {"tts_audio_chunk", "ai_response"}
        ]
        assert len(stale_chunks) == 0
        ai_after = next(
            e for e in after_events if e.get("type") == "ai_response" and e.get("utterance_id") == "utt-after-int"
        )
        assert "one thousand nine hundred" in ai_after["text"].lower() and "1,999" not in ai_after["text"]


def test_background_impulse_noise_and_ai_echo_never_trigger_false_interruption():
    # Transient 45Hz/sub-vocal thump or click must NOT count as barge-in
    thump_pcm = _make_impulse_noise_pcm(duration_ms=40, amplitude=6500)
    res_thump = audio_svc.analyze_pcm_speech_frame(thump_pcm, sample_rate=8000, noise_floor_rms=70.0)
    assert res_thump["is_barge_in"] is False

    # Genuine vocal speech at high amplitude cleanly registers vocal_ratio >= 0.42 & is_barge_in=True
    vocal_pcm = _make_vocal_pcm(duration_ms=40, amplitude=4500)
    res_vocal = audio_svc.analyze_pcm_speech_frame(vocal_pcm, sample_rate=8000, noise_floor_rms=70.0)
    assert res_vocal["vocal_ratio"] >= 0.42
    assert res_vocal["is_barge_in"] is True


def test_short_acknowledgement_vs_normal_turn_taking_and_exotel_echo_immunity(
    interruption_env, monkeypatch
):
    client, _SessionLocal = interruption_env
    monkeypatch.setattr(exotel_mod.settings, "EXOTEL_API_KEY", None)
    monkeypatch.setattr(exotel_mod.settings, "EXOTEL_API_TOKEN", None)
    monkeypatch.setattr(exotel_mod.settings, "EXOTEL_WEBHOOK_TOKEN", None)
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-gemini-key")

    captured_stt = []

    async def fake_transcribe(pcm_bytes, *, sample_rate=8000, language="English"):
        captured_stt.append(len(pcm_bytes))
        if len(captured_stt) == 1:
            return "Okay, yes please"
        return "Tell me about Advance Plan"

    async def fake_synth_chunks(text, *, language="English", target_sample_rate=8000):
        pcm = _make_vocal_pcm(duration_ms=2600, sample_rate=target_sample_rate, amplitude=2500)
        return [audio_svc.encode_pcm_base64(c) for c in audio_svc.chunk_pcm_for_exotel(pcm)]

    async def fake_gemini(**kwargs):
        q = (kwargs.get("query") or "").lower()
        if "okay" in q:
            return "Great! Shall I book a demo for Monday?"
        return "The Advance Plan is 2,999 rupees per year."

    monkeypatch.setattr(call_ws_mod, "transcribe_telephone_pcm", fake_transcribe)
    monkeypatch.setattr(call_ws_mod, "synthesize_exotel_chunks", fake_synth_chunks)
    monkeypatch.setattr(orch_mod, "generate_gemini_chat", fake_gemini)

    echo_spike_b64 = base64.b64encode(_make_vocal_pcm(duration_ms=40, amplitude=3500)).decode("ascii")
    short_ack_b64 = base64.b64encode(_make_vocal_pcm(duration_ms=25, amplitude=3800)).decode("ascii")
    normal_speech_b64 = base64.b64encode(_make_vocal_pcm(duration_ms=420, amplitude=3000)).decode("ascii")
    silence_b64 = base64.b64encode(_make_silence_pcm(duration_ms=600)).decode("ascii")

    with client.websocket_connect("/ws/exotel/media?sample-rate=8000") as ws:
        ws.send_json({"event": "connected"})
        ws.send_json({
            "event": "start",
            "stream_sid": "MZ_ACK_01",
            "start": {"stream_sid": "MZ_ACK_01", "call_sid": "CA_ACK_01"},
        })
        assert ws.receive_json()["event"] == "media"

        # 1. AI speaker echo during initial echo-guard (<0.25s) must raise echo floor & NEVER clear playback
        for _ in range(3):
            ws.send_json({"event": "media", "stream_sid": "MZ_ACK_01", "media": {"payload": echo_spike_b64}})

        # 2. Past echo guard, very short acknowledgement (<100ms = 3x25ms) must NOT falsely cancel greeting
        time.sleep(0.27)
        for _ in range(3):
            ws.send_json({"event": "media", "stream_sid": "MZ_ACK_01", "media": {"payload": short_ack_b64}})

        saw_clear = False
        while True:
            ev = ws.receive_json()
            if ev.get("event") == "clear":
                saw_clear = True
            if ev.get("event") == "mark" and ev.get("mark", {}).get("name") == "greeting":
                ws.send_json({"event": "mark", "stream_sid": "MZ_ACK_01", "mark": {"name": "greeting"}})
                break
        assert saw_clear is False

        # 3. Normal turn-taking after greeting mark -> brief customer acknowledgement processed normally
        ws.send_json({"event": "media", "stream_sid": "MZ_ACK_01", "media": {"payload": normal_speech_b64}})
        ws.send_json({"event": "media", "stream_sid": "MZ_ACK_01", "media": {"payload": silence_b64}})
        while True:
            ev = ws.receive_json()
            if ev.get("event") == "mark" and ev.get("mark", {}).get("name") == "turn-1":
                ws.send_json({"event": "mark", "stream_sid": "MZ_ACK_01", "mark": {"name": "turn-1"}})
                break

        # 4. Second normal turn preserves listening without stuck states
        ws.send_json({"event": "media", "stream_sid": "MZ_ACK_01", "media": {"payload": normal_speech_b64}})
        ws.send_json({"event": "media", "stream_sid": "MZ_ACK_01", "media": {"payload": silence_b64}})
        while True:
            ev = ws.receive_json()
            if ev.get("event") == "mark" and ev.get("mark", {}).get("name") == "turn-2":
                break
        ws.send_json({"event": "stop", "stream_sid": "MZ_ACK_01"})

    assert len(captured_stt) == 2
