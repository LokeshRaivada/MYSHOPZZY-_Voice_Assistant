"""Real-time conversational voice tests: streaming Gemini, Sarvam TTS chunks, barge-in, multilingual, memory, reconnect."""

import asyncio
import base64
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
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.api.routes import voice_ws as voice_ws_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import qdrant_service as qdrant_module  # noqa: E402
from app.services import sarvam_tts_service as tts_module  # noqa: E402
from app.services import voice_orchestrator as orch_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def realtime_client(tmp_path, monkeypatch):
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
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client

    qdrant_module.reset_qdrant_client_cache()
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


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
    monkeypatch.setattr(orch_module.settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(tts_module.settings, "SARVAM_API_KEY", "test-sarvam-key")

    async def fake_stream_gemini(**kwargs):
        q = (kwargs.get("query") or "").lower()
        if "slow" in q:
            for tok, delay in [
                ("First ", 0.01),
                ("sentence is slow. ", 0.12),
                ("Second ", 0.12),
                ("sentence ", 0.12),
                ("never finishes.", 0.12),
            ]:
                if delay:
                    await asyncio.sleep(delay)
                yield tok
        else:
            yield "HEITS "
            yield "supports real-time barge-in."

    async def fake_sarvam_tts(text, *, language="English", voice_id=None, **kwargs):
        return tts_module.SarvamTtsResult(
            audio_bytes=b"ID3-SARVAM-CHUNK",
            media_type="audio/mpeg",
            provider="sarvam",
            voice_id=voice_id or "shubh_enhi_companion",
            sample_rate=22050,
            latency_ms=10.0,
        )

    monkeypatch.setattr(orch_module, "stream_gemini_chat", fake_stream_gemini)
    monkeypatch.setattr(voice_ws_module, "synthesize_sarvam_tts", fake_sarvam_tts)

    with realtime_client.websocket_connect(
        "/ws/voice?language=English&tts_provider=sarvam&stream=1"
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["stream_enabled"] is True
        assert "Auto" in started["supported_languages"]
        assert started["conversation_state"] == "LISTENING"

        # 1. Start slow turn, receive delta, then interrupt (barge-in)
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
        interrupted_events = _receive_until(ws, {"interrupted"})
        assert interrupted_events[-1]["conversation_state"] == "INTERRUPTED"

        # 2. Follow up with fast turn -> verify streamed Sarvam audio chunks
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-fast-2",
                "text": "Does HEITS support barge-in?",
                "stream": True,
            }
        )
        fast_events = _receive_until(ws, {"tts_stream_end", "error"})
        ai_final = next(e for e in fast_events if e.get("type") == "ai_response")
        assert ai_final["utterance_id"] == "utt-fast-2"
        assert ai_final["mode"] == "gemini"
        assert ai_final["tts_provider"] == "sarvam"
        chunks = [e for e in fast_events if e.get("type") == "tts_audio_chunk"]
        assert len(chunks) >= 1
        assert base64.b64decode(chunks[0]["audio_base64"]) == b"ID3-SARVAM-CHUNK"

        # 3. Duplicate utterance_id ignored
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-fast-2",
                "text": "Duplicate request",
                "stream": True,
            }
        )
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_multilingual_auto_detection_telugu_hindi_multiturn_rag_and_reconnect(
    realtime_client: AuthenticatedTestClient, monkeypatch
):
    monkeypatch.setattr(orch_module.settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(tts_module.settings, "SARVAM_API_KEY", "test-sarvam-key")

    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("Java is a high-level language developed by James Gosling at Sun Microsystems.")
    d.save(buf)
    up = realtime_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "Java_Guide.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    captured_histories = []

    async def multilingual_stream(**kwargs):
        system_msg = kwargs.get("system_prompt") or ""
        user_q = kwargs.get("query") or ""
        captured_histories.append(list(kwargs.get("history") or []))

        if "Telugu" in system_msg:
            yield "హలో, ఇది "
            yield "తెలుగు సమాధానం."
        elif "Hindi" in system_msg:
            yield "नमस्ते, यह "
            yield "हिन्दी उत्तर है।"
        elif "when was it released" in user_q.lower():
            yield "It was first released in 1995."
        else:
            yield "James Gosling and his team at Sun Microsystems."

    async def fake_gemini_summary(**kwargs):
        return "Summary: Multilingual support enquiry resolved."

    async def fake_sarvam_tts(text, *, language="English", voice_id=None, **kwargs):
        speaker = tts_module.resolve_sarvam_speaker(language, voice_id=voice_id)
        return tts_module.SarvamTtsResult(
            audio_bytes=b"ID3-FAKE",
            media_type="audio/mpeg",
            provider="sarvam",
            voice_id=speaker,
            sample_rate=22050,
            latency_ms=8.0,
        )

    monkeypatch.setattr(orch_module, "stream_gemini_chat", multilingual_stream)
    monkeypatch.setattr(orch_module, "generate_gemini_chat", fake_gemini_summary)
    monkeypatch.setattr(voice_ws_module, "synthesize_sarvam_tts", fake_sarvam_tts)

    conv_id = None
    with realtime_client.websocket_connect(
        "/ws/voice?language=Auto&tts_provider=sarvam&stream=1"
    ) as ws:
        started = ws.receive_json()
        conv_id = started["conversation_id"]
        assert started["language"] == "Auto"

        # 1. Telugu turn -> Telugu Sarvam speaker
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-te-1",
                "text": "MyShopzzy గురించి చెప్పండి",
                "stream": True,
            }
        )
        te_events = _receive_until(ws, {"tts_stream_end", "error"})
        te_ai = next(e for e in te_events if e.get("type") == "ai_response")
        assert te_ai["language"] == "Telugu"
        te_chunks = [e for e in te_events if e.get("type") == "tts_audio_chunk"]
        assert te_chunks[0]["voice_id"] == "kavitha_te_conversation"

        # 2. Hindi turn -> keeps ONE session voice speaker locked while only language_code changes
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-hi-2",
                "text": "MyShopzzy के बारे में बताएं",
                "stream": True,
            }
        )
        hi_events = _receive_until(ws, {"tts_stream_end", "error"})
        hi_ai = next(e for e in hi_events if e.get("type") == "ai_response")
        assert hi_ai["language"] == "Hindi"
        hi_chunks = [e for e in hi_events if e.get("type") == "tts_audio_chunk"]
        assert hi_chunks[0]["voice_id"] == te_chunks[0]["voice_id"] == "kavitha_te_conversation"

        # 3. English RAG Turn 1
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

    # Reconnect and verify conversation memory carried across reconnect
    with realtime_client.websocket_connect(
        f"/ws/voice?language=English&tts_provider=sarvam&stream=1&conversation_id={conv_id}"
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
        assert any(
            "James Gosling" in m.get("content", "") for m in captured_histories[-1]
        )

        ws_reconnected.send_json({"type": "end_session", "duration_seconds": 18})
        ended = ws_reconnected.receive_json()
        assert ended["type"] == "session_ended"
        assert ended["status"] == "resolved"

    realtime_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


def test_gemini_transient_server_error_retries_and_recovers_voice_session(
    realtime_client, monkeypatch, caplog
):
    from types import SimpleNamespace
    from app.services import gemini_service as gem_mod
    from app.services import voice_orchestrator as orch_mod

    class ServerError(Exception):
        def __init__(self, code: int, message: str) -> None:
            self.code = code
            super().__init__(message)

    state = {"mode": "transient_once", "calls": 0}

    class FakeModels:
        async def generate_content_stream(self, **_kwargs):
            state["calls"] += 1
            if state["mode"] == "transient_once" and state["calls"] == 1:
                raise ServerError(503, "503 UNAVAILABLE for key AIzaFakeSecret1234567890")
            if state["mode"] == "always_503":
                raise ServerError(503, "503 UNAVAILABLE high demand AIzaFakeSecret1234567890")

            async def _gen():
                yield SimpleNamespace(text="Recovered Gemini streaming reply.")

            return _gen()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.aio = SimpleNamespace(models=FakeModels())

    async def fast_sleep(_sec):
        return None

    monkeypatch.setattr(gem_mod.genai, "Client", FakeClient)
    monkeypatch.setattr(gem_mod.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(gem_mod.settings, "GEMINI_API_KEY", "AIzaFakeSecret1234567890")
    monkeypatch.setattr(gem_mod.settings, "GEMINI_MAX_RETRIES", 2)
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "AIzaFakeSecret1234567890")

    with caplog.at_level("WARNING", logger="heits.gemini"):
        with realtime_client.websocket_connect("/ws/voice?language=English&stream=1") as ws:
            ws.receive_json()

            # 1. Transient 503 retries transparently and succeeds on attempt 2
            ws.send_json(
                {
                    "type": "user_message",
                    "utterance_id": "utt-retry-ok",
                    "text": "Hello retry check",
                    "stream": True,
                }
            )
            ev1 = _receive_until(ws, {"ai_response", "error"})
            ai1 = next(e for e in ev1 if e.get("type") == "ai_response")
            assert "Recovered Gemini streaming reply." in ai1["text"]
            assert state["calls"] == 2

            # 2. Persistent 503 sends recoverable error without crashing or exposing secrets
            state["mode"] = "always_503"
            state["calls"] = 0
            ws.send_json(
                {
                    "type": "user_message",
                    "utterance_id": "utt-persist-503",
                    "text": "Trigger persistent 503",
                    "stream": True,
                }
            )
            ev2 = _receive_until(ws, {"error"})
            err = next(e for e in ev2 if e.get("type") == "error")
            assert err["code"] == "GEMINI_SERVER_ERROR"
            assert err["recoverable"] is True
            assert err["state"] == "listening"
            assert "AIzaFakeSecret" not in err["message"]
            assert state["calls"] == 3

            # 3. Same WebSocket session remains usable immediately afterward
            state["mode"] = "ok"
            ws.send_json(
                {
                    "type": "user_message",
                    "utterance_id": "utt-after-err",
                    "text": "Are you still listening?",
                    "stream": True,
                }
            )
            ev3 = _receive_until(ws, {"ai_response", "error"})
            assert any(e.get("type") == "ai_response" for e in ev3)

    assert "AIzaFakeSecret" not in caplog.text


def test_hybrid_intent_routing_privacy_and_shared_exotel_call_agent(
    realtime_client, monkeypatch
):
    from app.models.customer import Customer
    from app.services import call_orchestrator as call_orch_mod
    from app.services import knowledge_service as knowledge_mod
    from app.services import rag_service as rag_mod
    from app.services import voice_orchestrator as orch_mod
    from app.api.routes import voice_ws as voice_ws_mod

    # Upload HEITS profile doc (without revenue numbers)
    doc_buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph("HEITS builds enterprise AI voice assistants, cloud workflows, and custom web platforms.")
    d.add_paragraph("HEITS support hours are Monday to Friday 9 AM to 7 PM IST.")
    d.save(doc_buf)
    doc_bytes = doc_buf.getvalue()
    up = realtime_client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Overview.docx",
                doc_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    # Seed private customer record to verify unverified caller privacy
    with voice_ws_mod.SessionLocal() as db:
        db.add(
            Customer(
                name="Priya Sharma",
                phone="+919988776655",
                email="priya.private@example.com",
                customer_type="Returning Customer",
                enquiry_category="Billing Dispute",
                previous_summary="Secret private billing note Rs 99999.",
            )
        )
        db.commit()

    captured_prompts = []

    async def fake_stream(**kwargs):
        captured_prompts.append(kwargs)
        q = kwargs.get("query", "").lower()
        sys_p = kwargs.get("system_prompt", "")
        if "UNKNOWN" in sys_p or "revenue" in q or "STRICT COMPANY GROUNDING" in sys_p:
            yield "Verified HEITS annual revenue information is not available in our current records."
        elif "HYBRID RESPONSE RULE" in sys_p:
            yield "HEITS builds custom enterprise AI voice assistants, while in general RAG combines retrieval with LLMs."
        elif "GENERAL KNOWLEDGE MODE" in sys_p:
            yield "Artificial intelligence is software designed to perform tasks requiring human intelligence."
        elif "requested to speak with a human" in sys_p:
            yield "I can connect you with HEITS Tier-2 Solutions Desk right away."
        else:
            yield "HEITS provides AI voice assistants and cloud platforms."

    async def fake_chat(**kwargs):
        out = []
        async for ch in fake_stream(**kwargs):
            out.append(ch)
        return "".join(out)

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", fake_stream)
    monkeypatch.setattr(orch_mod, "generate_gemini_chat", fake_chat)
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-gemini-key")

    with realtime_client.websocket_connect("/ws/voice?language=English&stream=1") as ws:
        ws.receive_json()

        # 1. HEITS company question -> RAG
        ws.send_json({"type": "user_message", "utterance_id": "r-1", "text": "What services does HEITS offer?", "stream": True})
        e1 = next(e for e in _receive_until(ws, {"ai_response"}) if e.get("type") == "ai_response")
        assert e1["intent_route"] == "company_specific"
        assert e1["rag_used"] is True
        assert e1["general_knowledge_used"] is False

        # 2. General AI question -> general_knowledge (no RAG needed, not rejected)
        ws.send_json({"type": "user_message", "utterance_id": "r-2", "text": "What is Artificial Intelligence?", "stream": True})
        e2 = next(e for e in _receive_until(ws, {"ai_response"}) if e.get("type") == "ai_response")
        assert e2["intent_route"] == "general_knowledge"
        assert e2["rag_used"] is False
        assert e2["general_knowledge_used"] is True
        assert "intelligence" in e2["text"].lower()

        # 3. Follow-up on previous general turn -> stays general_knowledge without rejecting
        ws.send_json({"type": "user_message", "utterance_id": "r-3", "text": "Tell me more about it", "stream": True})
        e3 = next(e for e in _receive_until(ws, {"ai_response"}) if e.get("type") == "ai_response")
        assert e3["intent_route"] == "follow_up_general"
        assert e3["rag_used"] is False
        assert e3["general_knowledge_used"] is True

        # 4. Mixed HEITS + general question -> mixed (uses both)
        ws.send_json({"type": "user_message", "utterance_id": "r-4", "text": "What services does HEITS offer and what is Retrieval-Augmented Generation in general?", "stream": True})
        e4 = next(e for e in _receive_until(ws, {"ai_response"}) if e.get("type") == "ai_response")
        assert e4["intent_route"] == "mixed"
        assert e4["rag_used"] is True
        assert e4["general_knowledge_used"] is True

        # 5. Unknown company revenue -> unknown_company_info grounded refusal
        ws.send_json({"type": "user_message", "utterance_id": "r-5", "text": "What was HEITS annual revenue in 2025?", "stream": True})
        e5 = next(e for e in _receive_until(ws, {"ai_response"}) if e.get("type") == "ai_response")
        assert e5["intent_route"] == "unknown_company_info"
        assert e5["rag_used"] is True
        assert e5["general_knowledge_used"] is False
        assert "not available" in e5["text"].lower()

        # 6. Human transfer request -> escalation_status offered
        ws.send_json({"type": "user_message", "utterance_id": "r-6", "text": "Can I speak with a human agent?", "stream": True})
        e6 = next(e for e in _receive_until(ws, {"ai_response"}) if e.get("type") == "ai_response")
        assert e6["intent_route"] == "human_transfer"
        assert e6["escalation_status"] == "offered"

    # 7. Exotel call agent uses same orchestrator AND protects unverified customer privacy
    with voice_ws_mod.SessionLocal() as db:
        import asyncio
        exo_general = asyncio.run(
            call_orch_mod.generate_telephone_reply(
                db, caller_text="What is Java programming?", history=[], language="English"
            )
        )
        assert exo_general["intent_route"] == "general_knowledge"
        assert exo_general["rag_used"] is False

        exo_priv = asyncio.run(
            call_orch_mod.generate_telephone_reply(
                db,
                caller_text="Tell me Priya Sharma previous summary",
                history=[],
                language="English",
                identity_verified=False,
            )
        )
        assert "Secret private billing note" not in captured_prompts[-1]["context_text"]
        assert "NOT verified" in captured_prompts[-1]["system_prompt"]

    realtime_client.delete(f"/api/v1/knowledge/documents/{doc_id}")


def test_english_first_auto_greeting_mixed_english_telugu_and_locked_male_voice(
    realtime_client, monkeypatch
):
    from types import SimpleNamespace
    from app.services import sarvam_stt_service as stt_mod

    monkeypatch.setattr(orch_module.settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(tts_module.settings, "SARVAM_API_KEY", "test-sarvam-key")
    monkeypatch.setattr(stt_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")

    captured_stt_kwargs = []
    captured_tts_calls = []

    class FakeSttApi:
        async def transcribe(self, **kwargs):
            captured_stt_kwargs.append(kwargs)
            return SimpleNamespace(
                transcript="Hello, నేను HEITS services గురించి information కావాలి.",
                language_code="te-IN",
            )

    class FakeSttClient:
        def __init__(self, **_kwargs):
            self.speech_to_text = FakeSttApi()

    async def fake_stream(**kwargs):
        yield "HEITS provides AI voice assistants, full-stack web platforms, and cloud engineering."

    async def fake_sarvam_tts(text, *, language="English", voice_id=None, **kwargs):
        speaker = tts_module.resolve_sarvam_speaker(language, voice_id=voice_id)
        captured_tts_calls.append((language, speaker, text))
        return tts_module.SarvamTtsResult(
            audio_bytes=b"ID3-MALE-VOICE",
            media_type="audio/mpeg",
            provider="sarvam",
            voice_id=speaker,
            sample_rate=22050,
            latency_ms=9.0,
        )

    async def fake_gemini_summary(**_kwargs):
        return "Summary: Caller inquired about HEITS services in English and Telugu."

    monkeypatch.setattr(stt_mod, "AsyncSarvamAI", FakeSttClient)
    monkeypatch.setattr(orch_module, "stream_gemini_chat", fake_stream)
    monkeypatch.setattr(orch_module, "generate_gemini_chat", fake_gemini_summary)
    monkeypatch.setattr(voice_ws_module, "synthesize_sarvam_tts", fake_sarvam_tts)

    # 1. Verify mixed English+Telugu intent classification & code-mix analysis (no translation delay)
    for phrase in [
        "Hello, nenu MyShopzzy plans gurinchi information kavali.",
        "Can you explain POS and Shiprocket features gurinchi?",
        "Mee company online store plans enti?",
        "I want to know about your MyShopzzy Pro plan, konchem explain cheyyandi.",
    ]:
        intent = orch_module.classify_conversation_intent(phrase)
        assert intent["use_rag"] is True
        mix = orch_module.analyze_multilingual_turn(phrase, "English")
        assert mix["is_mixed"] is True
        assert mix["code_mix_instruction"]

    # 2. Verify WebSocket call starts in English with automatic greeting + locked male voice (sunny_en_social)
    with realtime_client.websocket_connect(
        "/ws/voice?language=English&tts_provider=sarvam&voice_id=sunny_en_social&stream=1&greet=1"
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["language"] == "English"
        assert started["resolved_language"] == "English"
        conv_id = started["conversation_id"]

        greet_events = _receive_until(ws, {"tts_stream_end", "error"})
        greet_ai = next(e for e in greet_events if e.get("type") == "ai_response")
        assert greet_ai["is_greeting"] is True
        assert "MyShopzzy" in greet_ai["text"]
        assert greet_ai["voice_id"] == "sunny_en_social"

        # 3. Audio turn in default English mode using Saaras v4 codemix + unknown detection
        ws.send_json({"type": "audio_start", "utterance_id": "utt-mix-1", "language": "English", "voice_id": "sunny_en_social"})
        assert ws.receive_json()["type"] == "status"
        ws.send_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 600)
        assert ws.receive_json()["type"] == "audio_ack"
        ws.send_json({"type": "audio_end", "utterance_id": "utt-mix-1", "language": "English", "voice_id": "sunny_en_social", "stream": True})

        mix_events = _receive_until(ws, {"tts_stream_end", "error"})
        tr = next(e for e in mix_events if e.get("type") == "transcription")
        assert "HEITS services" in tr["text"]
        assert "గురించి" in tr["text"]
        ai_ev = next(e for e in mix_events if e.get("type") == "ai_response")
        assert ai_ev["requested_language"] == "English"
        # Same male voice speaker kept throughout the call (no female switch!)
        assert ai_ev["voice_id"] == "sunny_en_social"

        ws.send_json({"type": "end_session", "duration_seconds": 42})
        ended = ws.receive_json()
        assert ended["type"] == "session_ended"

    assert captured_stt_kwargs[0]["mode"] == "codemix"
    assert captured_stt_kwargs[0]["language_code"] == "unknown"
    assert all(sp == "sunny_en_social" for _, sp, _ in captured_tts_calls)

    conv_res = realtime_client.get(f"/api/v1/conversations/{conv_id}").json()
    assert conv_res["duration_seconds"] >= 42
    assert conv_res["summary"] is not None


def test_browser_ws_streams_bulbul_wav_chunks_at_calm_conversational_pace(
    realtime_client, monkeypatch
):
    from app.services import sarvam_tts_service as tts_svc

    monkeypatch.setattr(orch_module.settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(tts_svc.settings, "SARVAM_API_KEY", "test-sarvam-key")

    ws_calls = []

    async def fake_stream(**_kwargs):
        yield "Sure thing, happy to help. "
        yield "MyShopzzy helps businesses launch online stores."

    async def fake_bulbul_ws(text_segments, *, language="English", voice_id=None, output_audio_codec="linear16", pace=None, temperature=None, **_kwargs):
        collected = []
        async for seg in text_segments:
            collected.append(seg)
        ws_calls.append({"language": language, "voice_id": voice_id, "codec": output_audio_codec, "pace": pace, "temperature": temperature, "segments": collected})
        yield (b"\x10\x00" * 2400), "audio/pcm", voice_id or "sunny_en_social"

    monkeypatch.setattr(orch_module, "stream_gemini_chat", fake_stream)
    monkeypatch.setattr(voice_ws_module, "stream_sarvam_tts_websocket", fake_bulbul_ws)

    with realtime_client.websocket_connect(
        "/ws/voice?language=English&tts_provider=sarvam&voice_id=sunny_en_social&stream=1"
    ) as ws:
        ws.receive_json()
        ws.send_json({"type": "user_message", "utterance_id": "utt-ws-bulbul", "text": "What does MyShopzzy offer?", "language": "English", "stream": True})
        evs = _receive_until(ws, {"tts_stream_end", "error"})
        chunks = [e for e in evs if e.get("type") == "tts_audio_chunk"]
        assert len(chunks) >= 1
        assert chunks[0]["media_type"] == "audio/wav"
        decoded_hdr = base64.b64decode(chunks[0]["audio_base64"])[:4]
        assert decoded_hdr == b"RIFF"
        assert ws_calls[0]["codec"] == "linear16"
        assert ws_calls[0]["pace"] == 1.0
        assert ws_calls[0]["temperature"] == 0.75
        assert ws_calls[0]["voice_id"] == "sunny_en_social"
