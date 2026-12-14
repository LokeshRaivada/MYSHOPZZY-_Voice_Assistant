"""Regression tests for cloned voice consistency, noise filtering, and latency caching fixes."""

import asyncio
import math
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import wave

from fastapi.testclient import TestClient
import numpy as np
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
from app.models.voice_profile import VoiceProfile  # noqa: E402
from app.services import gemini_service as gemini_mod  # noqa: E402
from app.services import sarvam_stt_service as stt_mod  # noqa: E402
from app.services import sarvam_tts_service as tts_mod  # noqa: E402
from app.services import voice_cloning_service as clone_mod  # noqa: E402
from app.services import voice_orchestrator as voice_orch_mod  # noqa: E402
from app.services.telephony.call_audio_service import (  # noqa: E402
    pcm_noise_reduction_metrics,
    preprocess_pcm_speech,
)
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def cloned_consistency_client(tmp_path, monkeypatch):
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
        def _fk(dbapi_conn, _rec):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def override_get_db():
        db: Session = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr("app.api.routes.voice_ws.SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(tts_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")
    monkeypatch.setattr(clone_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")
    monkeypatch.setattr(gemini_mod.settings, "GEMINI_API_KEY", "test-gemini-key")

    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)
    with TestingSessionLocal() as db:
        db.add(
            VoiceProfile(
                voice_name="Founder Personal Voice",
                provider="sarvam_voice_cloning",
                provider_voice_id="svc-consistent-clone-999",
                reference_language="English",
                status="ready",
                is_active=True,
            )
        )
        db.commit()

    with AuthenticatedTestClient(app, admin_token) as admin_client:
        yield admin_client, TestingSessionLocal

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_mic_and_typed_text_enforce_identical_cloned_voice_id(cloned_consistency_client, monkeypatch):
    admin_client, _ = cloned_consistency_client
    captured_tts_voice_ids = []

    async def fake_transcribe(audio_bytes, *, language="Auto", fallback_language="English", db=None, **_kwargs):
        return {
            "text": "What services does HEITS offer?",
            "raw_transcript": "What services does HEITS offer?",
            "language": "English",
            "requested_language": language,
            "detected_language": "en-in",
            "language_probability": 1.0,
            "duration_seconds": 0.9,
            "processing_seconds": 0.08,
            "stt_ms": 80.0,
            "ambiguous_entity": None,
        }

    async def fake_stream_assistant(*_args, **_kwargs):
        yield {
            "event": "rag_ready",
            "mode": "gemini",
            "model": "gemini-2.5-flash",
            "sources": [],
            "grounded": False,
            "retrieval_mode": "qdrant_hybrid",
            "total_chunks_searched": 0,
            "language": "English",
            "bcp47": "en-IN",
            "rag_ms": 12.0,
            "intent_route": "company_specific",
            "rag_used": True,
            "general_knowledge_used": False,
            "escalation_status": "none",
        }
        yield {"event": "delta", "text": "HEITS builds AI voice assistants. "}
        yield {"event": "delta", "text": "We support English, Telugu, and Hindi."}
        yield {
            "event": "complete",
            "text": "HEITS builds AI voice assistants. We support English, Telugu, and Hindi.",
            "mode": "gemini",
            "model": "gemini-2.5-flash",
            "sources": [],
            "grounded": False,
            "retrieval_mode": "qdrant_hybrid",
            "total_chunks_searched": 0,
            "language": "English",
            "bcp47": "en-IN",
            "rag_ms": 12.0,
            "llm_first_token_ms": 15.0,
            "llm_ms": 30.0,
            "intent_route": "company_specific",
            "rag_used": True,
            "general_knowledge_used": False,
            "escalation_status": "none",
        }

    async def fake_cloned_convert(text, *, voice_id, language="English", pace=None, **_kwargs):
        captured_tts_voice_ids.append(("clone", voice_id, language, pace, text))
        return clone_mod.ClonedSpeechResult(
            audio_bytes=b"ID3\x03\x00\x00\x00fake-mp3",
            media_type="audio/mpeg",
            provider="sarvam_voice_cloning",
            voice_id=voice_id,
            language_code="en-IN",
            sample_rate=24000,
            audio_duration=0.4,
            request_id="req-clone-1",
            latency_ms=18.0,
        )

    monkeypatch.setattr("app.api.routes.voice_ws.transcribe_sarvam_audio", fake_transcribe)
    monkeypatch.setattr("app.api.routes.voice_ws.stream_assistant_response", fake_stream_assistant)
    monkeypatch.setattr(clone_mod, "synthesize_cloned_speech_streamed", fake_cloned_convert)

    # Even if client connects requesting browser TTS during startup race, active clone must be enforced
    with admin_client.websocket_connect(
        "/ws/voice?language=English&tts_provider=browser&stream=1&text_only=1"
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["cloned_voice_active"] is True
        assert started["tts_provider"] == "sarvam_voice_cloning"
        assert started["cloned_voice"]["voice_id"] == "svc-consistent-clone-999"

        # Attempting to switch to browser while clone is active keeps Sarvam cloning locked
        ws.send_json({"type": "set_tts_provider", "provider": "browser"})
        prov_ev = ws.receive_json()
        assert prov_ev["type"] == "tts_provider_updated"
        assert prov_ev["provider"] == "sarvam"
        assert prov_ev["cloned_voice_locked"] is True

        # 1) Typed-text turn (user_message)
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "typed-1",
                "text": "What services does HEITS offer?",
                "language": "English",
                "stream": True,
            }
        )
        typed_chunks = []
        typed_ai = None
        while True:
            ev = ws.receive_json()
            if ev["type"] == "tts_audio_chunk":
                typed_chunks.append(ev)
            elif ev["type"] == "ai_response":
                typed_ai = ev
            elif ev["type"] == "tts_stream_end":
                break
        assert len(typed_chunks) >= 2
        assert all(c["tts_provider"] == "sarvam_voice_cloning" for c in typed_chunks)
        assert all(c["voice_id"] == "svc-consistent-clone-999" for c in typed_chunks)
        assert typed_ai["tts_provider"] == "sarvam_voice_cloning"
        assert typed_ai["voice_id"] == "svc-consistent-clone-999"

        # 2) Microphone turn (audio_start + bytes + audio_end)
        ws.send_json({"type": "audio_start", "utterance_id": "mic-1", "language": "English"})
        assert ws.receive_json()["type"] == "status"
        ws.send_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 600)
        assert ws.receive_json()["type"] == "audio_ack"
        ws.send_json({"type": "audio_end", "utterance_id": "mic-1", "language": "English", "stream": True})

        mic_chunks = []
        mic_ai = None
        while True:
            ev = ws.receive_json()
            if ev["type"] == "tts_audio_chunk":
                mic_chunks.append(ev)
            elif ev["type"] == "ai_response":
                mic_ai = ev
            elif ev["type"] == "tts_stream_end":
                break
        assert len(mic_chunks) >= 2
        assert all(c["tts_provider"] == "sarvam_voice_cloning" for c in mic_chunks)
        assert all(c["voice_id"] == "svc-consistent-clone-999" for c in mic_chunks)
        assert mic_ai["voice_id"] == typed_ai["voice_id"] == "svc-consistent-clone-999"

    # 3) REST /voice/tts replay path uses exact same cloned voice even if UI passes a catalog voice_id
    tts_res = admin_client.post(
        "/api/v1/voice/tts",
        json={"text": "Hello in Telugu.", "language": "Telugu", "voice_id": "kavitha_te_conversation"},
    )
    assert tts_res.status_code == 200
    assert tts_res.headers.get("X-TTS-Provider") == "sarvam_voice_cloning"
    assert tts_res.headers.get("X-TTS-Voice-Id") == "svc-consistent-clone-999"
    assert len(captured_tts_voice_ids) >= 5
    assert all(item[1] == "svc-consistent-clone-999" for item in captured_tts_voice_ids)
    assert all(item[3] == 0.98 for item in captured_tts_voice_ids)


def test_speech_pace_setting_persists_and_applies_to_mic_typed_and_preview(cloned_consistency_client, monkeypatch):
    admin_client, _ = cloned_consistency_client
    captured_paces = []

    async def fake_transcribe(audio_bytes, *, language="Auto", fallback_language="English", db=None, **_kwargs):
        return {
            "text": "Hello in Hindi",
            "raw_transcript": "Hello in Hindi",
            "language": "Hindi",
            "requested_language": language,
            "detected_language": "hi-in",
            "language_probability": 1.0,
            "duration_seconds": 0.7,
            "processing_seconds": 0.05,
            "stt_ms": 50.0,
            "ambiguous_entity": None,
        }

    async def fake_stream_assistant(*_args, **kwargs):
        lang = kwargs.get("language_override") or "English"
        yield {
            "event": "rag_ready",
            "mode": "gemini",
            "model": "gemini-2.5-flash",
            "sources": [],
            "grounded": False,
            "retrieval_mode": "skipped_non_rag",
            "total_chunks_searched": 0,
            "language": lang,
            "bcp47": "hi-IN" if lang == "Hindi" else "en-IN",
            "rag_ms": 0.0,
            "intent_route": "general_knowledge",
            "rag_used": False,
            "general_knowledge_used": True,
            "escalation_status": "none",
        }
        yield {"event": "delta", "text": "Hello! HEITS is ready."}
        yield {
            "event": "complete",
            "text": "Hello! HEITS is ready.",
            "mode": "gemini",
            "model": "gemini-2.5-flash",
            "sources": [],
            "grounded": False,
            "retrieval_mode": "skipped_non_rag",
            "total_chunks_searched": 0,
            "language": lang,
            "bcp47": "hi-IN" if lang == "Hindi" else "en-IN",
            "rag_ms": 0.0,
            "llm_first_token_ms": 10.0,
            "llm_ms": 15.0,
            "intent_route": "general_knowledge",
            "rag_used": False,
            "general_knowledge_used": True,
            "escalation_status": "none",
        }

    async def fake_cloned_synth(text, *, voice_id, language="English", pace=None, **_kwargs):
        captured_paces.append((language, pace, voice_id))
        return clone_mod.ClonedSpeechResult(
            audio_bytes=b"ID3\x03\x00\x00\x00fake-mp3",
            media_type="audio/mpeg",
            provider="sarvam_voice_cloning",
            voice_id=voice_id,
            language_code="en-IN",
            sample_rate=24000,
            audio_duration=0.4,
            request_id="req-pace-1",
            latency_ms=12.0,
        )

    monkeypatch.setattr("app.api.routes.voice_ws.transcribe_sarvam_audio", fake_transcribe)
    monkeypatch.setattr("app.api.routes.voice_ws.stream_assistant_response", fake_stream_assistant)
    monkeypatch.setattr(clone_mod, "synthesize_cloned_speech_streamed", fake_cloned_synth)
    monkeypatch.setattr("app.api.routes.voice_cloning.synthesize_cloned_speech", fake_cloned_synth)

    # Default speech_pace is 0.98
    s_get = admin_client.get("/api/v1/settings")
    assert s_get.status_code == 200
    assert s_get.json()["settings"]["speech_pace"] == 0.98

    # Admin updates speech_pace to 1.25; persisted and enforced across typed + mic turns + preview
    s_put = admin_client.put("/api/v1/settings", json={"speech_pace": 1.25})
    assert s_put.status_code == 200
    assert s_put.json()["settings"]["speech_pace"] == 1.25

    with admin_client.websocket_connect("/ws/voice?language=English&tts_provider=sarvam&stream=1") as ws:
        started = ws.receive_json()
        assert started["tts"]["speech_pace"] == 1.25

        ws.send_json({"type": "user_message", "utterance_id": "pace-typed", "text": "Hello", "language": "English", "stream": True})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "ai_response":
                assert ev["speech_pace"] == 1.25
            if ev["type"] == "tts_stream_end":
                break

        ws.send_json({"type": "audio_start", "utterance_id": "pace-mic", "language": "Hindi"})
        assert ws.receive_json()["type"] == "status"
        ws.send_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 600)
        assert ws.receive_json()["type"] == "audio_ack"
        ws.send_json({"type": "audio_end", "utterance_id": "pace-mic", "language": "Hindi", "stream": True})
        while True:
            ev = ws.receive_json()
            if ev["type"] == "ai_response":
                assert ev["speech_pace"] == 1.25
            if ev["type"] == "tts_stream_end":
                break

    # Admin Voice Cloning preview uses configured speech_pace when pace is omitted
    prof_id = admin_client.get("/api/v1/voice-cloning/profiles").json()["items"][0]["id"]
    prev_res = admin_client.post(
        f"/api/v1/voice-cloning/profiles/{prof_id}/test",
        json={"text": "Telugu sample", "language": "Telugu"},
    )
    assert prev_res.status_code == 200
    assert prev_res.headers.get("X-Voice-Pace") == "1.25"
    assert len(captured_paces) >= 3
    assert all(p == 1.25 for (_l, p, _v) in captured_paces)
    assert {"English", "Hindi", "Telugu"}.issubset({l for (l, _p, _v) in captured_paces})



def test_backend_pcm_noise_reduction_removes_dc_and_hum_preserving_speech():
    sr = 8000
    n = sr  # 1 second
    t = np.arange(n, dtype=np.float64) / sr
    # Synthetic clean speech formant mix (450 Hz + 1250 Hz) + 60 Hz hum + DC offset
    speech = 6000.0 * np.sin(2 * math.pi * 450.0 * t) + 3500.0 * np.sin(2 * math.pi * 1250.0 * t)
    hum_and_dc = 2200.0 + 3000.0 * np.sin(2 * math.pi * 60.0 * t)
    raw_int16 = np.clip(np.rint(speech + hum_and_dc), -32768, 32767).astype("<i2")
    raw_pcm = raw_int16.tobytes()

    filtered_pcm = preprocess_pcm_speech(raw_pcm, sample_rate=sr)
    metrics = pcm_noise_reduction_metrics(raw_pcm, filtered_pcm, sample_rate=sr)

    assert metrics["raw_dc"] > 1800.0
    assert metrics["filtered_dc"] < 40.0
    assert metrics["low_band_attenuation_db"] >= 6.0
    assert abs(metrics["speech_band_delta_db"]) < 1.0


def test_first_tts_segment_triggers_early_and_query_embedding_cache(monkeypatch):
    first_seg, rest = tts_mod.extract_ready_tts_segment(
        "Hello there, welcome to HEITS enterprise voice support today. How may I assist?",
        is_first_segment=True,
    )
    assert first_seg.startswith("Hello there,")
    assert "How may I assist?" in rest

    # Query embedding cache avoids repeated Gemini embed_content network round-trips
    gemini_mod._QUERY_EMBED_CACHE.clear()
    embed_calls = 0

    class FakeModels:
        async def embed_content(self, **_kwargs):
            nonlocal embed_calls
            embed_calls += 1
            vec = [1.0] + [0.0] * 1535
            return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(gemini_mod, "_get_client", lambda: fake_client)

    async def _run():
        v1 = await gemini_mod.embed_texts_gemini(["What services does HEITS offer?"], task_type="RETRIEVAL_QUERY", dimensions=1536)
        v2 = await gemini_mod.embed_texts_gemini(["  what services   does heits offer? "], task_type="RETRIEVAL_QUERY", dimensions=1536)
        assert v1 == v2
        assert embed_calls == 1

    asyncio.run(_run())


def test_compact_history_and_topic_cache_stay_constant_over_long_calls():
    from app.services.memory_service import SessionMemoryService, compact_history_turns

    turns = []
    for idx in range(1, 21):
        turns.append({"role": "customer", "content": f"Question {idx}: Tell me about HEITS service module {idx} and architecture details."})
        turns.append({"role": "ai", "content": f"Answer {idx}: Sure thing, HEITS offers custom enterprise AI, web, cloud, and voice solutions for module {idx}."})

    compacted = compact_history_turns(turns, recent_turns=3)
    # 1 rolling summary entry + 6 most recent messages (3 turns) -> bounded O(1) size
    assert len(compacted) == 7
    assert compacted[0]["content"].startswith("[Earlier call context (")
    assert "Question 16" in compacted[0]["content"]
    assert "Question 20" in compacted[-2]["content"]
    assert sum(len(m["content"]) for m in compacted) < 1900

    mem = SessionMemoryService()
    for idx in range(1, 18):
        mem.append_turn("conv-long-1", role="customer", content=f"Turn {idx} question about HEITS", max_turns=10)
        mem.append_turn("conv-long-1", role="ai", content=f"Turn {idx} reply from Shubh", max_turns=10)
    compact_mem = mem.get_compact_history("conv-long-1", recent_turns=3)
    assert len(compact_mem) == 7
    assert "Turn 17" in compact_mem[-2]["content"]

