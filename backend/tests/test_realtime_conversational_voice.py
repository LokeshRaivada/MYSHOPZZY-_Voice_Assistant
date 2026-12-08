"""Real-time conversational voice tests: streaming, Piper chunks, barge-in, Auto multilingual, memory, RAG, and reconnect."""

import asyncio
import base64
import io
import json
import os
import sys
import wave
from pathlib import Path

from docx import Document as DocxDocument
import httpx
import pytest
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
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def realtime_client(monkeypatch):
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
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def _assert_b64_wav(b64_str: str) -> None:
    wav_bytes = base64.b64decode(b64_str)
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getnframes() > 200


class StreamingMockOllamaClient:
    """Mock async httpx client supporting both /api/chat streaming NDJSON and /api/tags."""

    def __init__(self, handler_fn, *args, **kwargs):
        self._handler_fn = handler_fn

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def stream(self, method, url, json=None, **kwargs):
        tokens = self._handler_fn(json or {})

        class _StreamCtx:
            status_code = 200

            async def __aenter__(self_ctx):
                return self_ctx

            async def __aexit__(self_ctx, *args):
                return False

            async def aiter_lines(self_ctx):
                for tok, delay in tokens:
                    if delay:
                        await asyncio.sleep(delay)
                    yield json_dumps({"message": {"content": tok}, "done": False})
                yield json_dumps({"message": {"content": ""}, "done": True})

        return _StreamCtx()

    async def post(self, url, json=None, **kwargs):
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Resolved multilingual conversation about HEITS and Java.",
                }
            },
            request=httpx.Request("POST", url),
        )


def json_dumps(obj):
    return json.dumps(obj, ensure_ascii=False)


def _receive_until(ws, stop_types):
    events = []
    while True:
        ev = ws.receive_json()
        events.append(ev)
        if ev.get("type") in stop_types:
            return events


def test_realtime_streaming_barge_in_and_duplicate_suppression(
    realtime_client: AuthenticatedTestClient, monkeypatch
):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    def fake_stream(payload):
        msgs = payload.get("messages") or []
        user_q = msgs[-1]["content"] if msgs else ""
        if "slow" in user_q.lower():
            return [
                ("First ", 0.01),
                ("sentence is slow. ", 0.12),
                ("Second ", 0.12),
                ("sentence ", 0.12),
                ("never finishes.", 0.12),
            ]
        return [("HEITS ", 0.0), ("supports real-time barge-in.", 0.0)]

    monkeypatch.setattr(
        ollama_module.httpx,
        "AsyncClient",
        lambda *a, **kw: StreamingMockOllamaClient(fake_stream, *a, **kw),
    )

    with realtime_client.websocket_connect(
        "/ws/voice?language=English&tts_provider=piper&stream=1"
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["stream_enabled"] is True
        assert "Auto" in started["supported_languages"]
        assert started["conversation_state"] == "LISTENING"

        # 1. Start a slow streaming turn, wait for first token delta, then trigger barge-in interrupt
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-slow-1",
                "text": "Give a slow explanation please.",
                "stream": True,
            }
        )
        first_events = _receive_until(ws, {"ai_text_delta", "error"})
        assert any(e.get("type") == "ai_stream_start" for e in first_events)
        assert first_events[-1]["utterance_id"] == "utt-slow-1"

        ws.send_json(
            {
                "type": "interrupt",
                "utterance_id": "utt-slow-1",
                "reason": "barge_in",
            }
        )
        interrupt_events = _receive_until(ws, {"interrupted"})
        assert interrupt_events[-1]["conversation_state"] == "INTERRUPTED"
        assert not any(
            e.get("type") == "ai_response" and e.get("utterance_id") == "utt-slow-1"
            for e in interrupt_events
        )

        # 2. Send fresh utterance -> duplicate sends with same ID are processed only once
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-fast-2",
                "text": "Does HEITS support barge-in?",
                "stream": True,
                "voice_id": "en_US-amy-medium",
            }
        )
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-fast-2",
                "text": "Does HEITS support barge-in?",
                "stream": True,
            }
        )

        turn2_events = _receive_until(ws, {"tts_stream_end", "error"})
        ai_res = next(e for e in turn2_events if e.get("type") == "ai_response")
        assert ai_res["utterance_id"] == "utt-fast-2"
        assert "barge-in" in ai_res["text"].lower()
        assert ai_res["metrics"]["llm_ms"] is not None
        assert ai_res["metrics"]["tts_ms"] is not None

        tts_chunks = [e for e in turn2_events if e.get("type") == "tts_audio_chunk"]
        assert len(tts_chunks) >= 1
        assert tts_chunks[0]["voice_id"] == "en_US-amy-medium"
        _assert_b64_wav(tts_chunks[0]["audio_base64"])

        # Switch voice mid-session & confirm acknowledgement
        ws.send_json({"type": "set_voice", "voice_id": "en_US-lessac-medium"})
        v_ev = ws.receive_json()
        assert v_ev == {"type": "voice_updated", "voice_id": "en_US-lessac-medium"}


def test_multilingual_auto_detection_telugu_hindi_multiturn_rag_and_reconnect(
    realtime_client: AuthenticatedTestClient, monkeypatch
):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    # Upload RAG document covering Java facts
    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph(
        "Java was developed by James Gosling and his team at Sun Microsystems and first released in 1995."
    )
    d.save(buf)
    up = realtime_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "Java_History.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    captured_prompts = []

    def multilingual_stream(payload):
        msgs = payload.get("messages") or []
        captured_prompts.append(msgs)
        system_msg = msgs[0]["content"] if msgs else ""
        user_q = msgs[-1]["content"] if msgs else ""

        if "Telugu" in system_msg:
            return [("హలో, ఇది ", 0.0), ("తెలుగు సమాధానం.", 0.0)]
        if "Hindi" in system_msg:
            return [("नमस्ते, यह ", 0.0), ("हिन्दी उत्तर है।", 0.0)]
        if "when was it released" in user_q.lower():
            return [("It was first released in 1995.", 0.0)]
        return [("James Gosling and his team at Sun Microsystems.", 0.0)]

    monkeypatch.setattr(
        ollama_module.httpx,
        "AsyncClient",
        lambda *a, **kw: StreamingMockOllamaClient(multilingual_stream, *a, **kw),
    )

    conv_id = None
    with realtime_client.websocket_connect(
        "/ws/voice?language=Auto&tts_provider=piper&stream=1"
    ) as ws:
        started = ws.receive_json()
        conv_id = started["conversation_id"]
        assert started["language"] == "Auto"

        # 1. Telugu turn in Auto mode -> script detected as Telugu -> Telugu response + Telugu Piper voice
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-te-1",
                "text": "హీట్స్ గురించి చెప్పండి",
                "stream": True,
            }
        )
        te_events = _receive_until(ws, {"tts_stream_end", "error"})
        te_ai = next(e for e in te_events if e.get("type") == "ai_response")
        assert te_ai["language"] == "Telugu"
        te_chunks = [e for e in te_events if e.get("type") == "tts_audio_chunk"]
        assert te_chunks[0]["voice_id"] == "te_IN-padmavathi-medium"
        _assert_b64_wav(te_chunks[0]["audio_base64"])

        # 2. Hindi turn in Auto mode -> script detected as Hindi -> Hindi response + Hindi Piper voice
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-hi-2",
                "text": "हीट्स के बारे में बताएं",
                "stream": True,
            }
        )
        hi_events = _receive_until(ws, {"tts_stream_end", "error"})
        hi_ai = next(e for e in hi_events if e.get("type") == "ai_response")
        assert hi_ai["language"] == "Hindi"
        hi_chunks = [e for e in hi_events if e.get("type") == "tts_audio_chunk"]
        assert hi_chunks[0]["voice_id"] == "hi_IN-rohan-medium"
        _assert_b64_wav(hi_chunks[0]["audio_base64"])

        # 3. English RAG Turn 1: "Who developed Java?"
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-en-3",
                "text": "Who developed Java?",
                "stream": True,
            }
        )
        en_events = _receive_until(ws, {"tts_stream_end", "error"})
        en_ai = next(e for e in en_events if e.get("type") == "ai_response")
        assert en_ai["language"] == "English"
        assert en_ai["grounded"] is True
        assert "James Gosling" in en_ai["text"]

    # Simulate WebSocket reconnect with conversation_id -> multi-turn follow-up "When was it released?"
    with realtime_client.websocket_connect(
        f"/ws/voice?language=English&tts_provider=piper&stream=1&conversation_id={conv_id}"
    ) as ws_reconnected:
        resumed = ws_reconnected.receive_json()
        assert resumed["type"] == "session_started"
        assert resumed["resumed"] is True
        assert len(resumed["messages"]) == 6

        ws_reconnected.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-en-4",
                "text": "When was it released?",
                "stream": True,
            }
        )
        followup_events = _receive_until(ws_reconnected, {"tts_stream_end", "error"})
        followup_ai = next(e for e in followup_events if e.get("type") == "ai_response")
        assert "1995" in followup_ai["text"]
        # Verify prior Java turn was injected into LLM message history
        assert any(
            "James Gosling" in m.get("content", "") for m in captured_prompts[-1]
        )

        # Clean session stop
        ws_reconnected.send_json({"type": "end_session", "duration_seconds": 18})
        ended = ws_reconnected.receive_json()
        assert ended["type"] == "session_ended"
        assert ended["status"] == "resolved"

    realtime_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


@pytest.mark.skipif(
    not os.getenv("TEST_LIVE_OLLAMA"),
    reason="Set TEST_LIVE_OLLAMA=1 when Ollama + qwen2.5:3b are running locally.",
)
def test_live_end_to_end_chunked_whisper_auto_ollama_stream_piper_and_memory(
    realtime_client: AuthenticatedTestClient, monkeypatch
):
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(ollama_module.settings, "OLLAMA_MODEL", "qwen2.5:3b")

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph(
        "HEITS office support hours are Monday to Friday from 9:30 AM to 6:30 PM IST. "
        "Java was created by James Gosling and first released in 1995."
    )
    d.save(buf)
    up = realtime_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Live_Realtime.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    doc_id = up.json()["id"]

    wav_bytes = (FIXTURES_DIR / "sample_heits_hours.wav").read_bytes()

    with realtime_client.websocket_connect(
        "/ws/voice?language=Auto&tts_provider=piper&stream=1"
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["language"] == "Auto"

        # Stream real English audio chunks while user speaks
        ws.send_json(
            {
                "type": "audio_start",
                "utterance_id": "utt-live-1",
                "language": "Auto",
                "speech_detected": True,
                "stream": True,
            }
        )
        st = ws.receive_json()
        assert st["conversation_state"] == "USER_SPEAKING"

        for idx in range(0, len(wav_bytes), 8192):
            ws.send_bytes(wav_bytes[idx : idx + 8192])
            assert ws.receive_json()["type"] == "audio_ack"

        ws.send_json(
            {
                "type": "audio_end",
                "utterance_id": "utt-live-1",
                "language": "Auto",
                "stream": True,
            }
        )
        turn_events = _receive_until(ws, {"tts_stream_end", "error"})
        tr = next(e for e in turn_events if e.get("type") == "transcription")
        assert tr["language"] == "English"
        assert "hours" in tr["text"].lower()

        ai_res = next(e for e in turn_events if e.get("type") == "ai_response")
        assert ai_res["mode"] == "ollama"
        assert ai_res["grounded"] is True
        assert ai_res["metrics"]["stt_ms"] > 0
        assert ai_res["metrics"]["llm_ms"] > 0
        assert ai_res["metrics"]["tts_ms"] > 0

        tts_chunks = [e for e in turn_events if e.get("type") == "tts_audio_chunk"]
        assert len(tts_chunks) >= 1
        _assert_b64_wav(tts_chunks[0]["audio_base64"])

        # Multi-turn follow-up: "Who developed Java?" -> "When was it released?"
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-live-2",
                "text": "Who developed Java?",
                "language": "English",
                "stream": True,
            }
        )
        t2 = _receive_until(ws, {"tts_stream_end", "error"})
        assert "gosling" in next(e for e in t2 if e.get("type") == "ai_response")["text"].lower()

        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-live-3",
                "text": "When was it released?",
                "language": "English",
                "stream": True,
            }
        )
        t3 = _receive_until(ws, {"tts_stream_end", "error"})
        assert "1995" in next(e for e in t3 if e.get("type") == "ai_response")["text"]

        ws.send_json({"type": "end_session", "duration_seconds": 24})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"

    realtime_client.delete(f"/api/v1/knowledge/documents/{doc_id}")
