"""Phase A standalone unit & integration tests for Sarvam Instant Voice Cloning service."""

import asyncio
import base64
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.core.database import Base, get_db  # noqa: E402
from app.core.security import create_access_token  # noqa: E402
from app.main import app  # noqa: E402
from app.models.voice_profile import VoiceProfile  # noqa: E402
from app.schemas.auth import UserRegisterRequest  # noqa: E402
from app.services import auth_service as auth_svc_mod  # noqa: E402
from app.services import call_orchestrator as call_orch_mod  # noqa: E402
from app.services import sarvam_tts_service as tts_mod  # noqa: E402
from app.services import voice_cloning_service as clone_mod  # noqa: E402
from app.services import voice_orchestrator as voice_orch_mod  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


def _make_wav_bytes(duration_ms: int = 300, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x02" * int(sample_rate * duration_ms / 1000))
    return buf.getvalue()


def test_validate_wav_and_mp3_and_reject_invalid_formats():
    wav_bytes = _make_wav_bytes()
    fname, mime = clone_mod.validate_reference_audio(wav_bytes, filename="My Voice!!.wav")
    assert fname == "My_Voice.wav"
    assert mime == "audio/wav"

    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
    mp3_name, mp3_mime = clone_mod.validate_reference_audio(mp3_bytes, filename="sample.mp3")
    assert mp3_name == "sample.mp3"
    assert mp3_mime == "audio/mpeg"

    with pytest.raises(clone_mod.VoiceCloningError) as exc_info:
        clone_mod.validate_reference_audio(b"not audio", filename="script.txt", content_type="text/plain")
    assert exc_info.value.code == "UNSUPPORTED_AUDIO_FORMAT"

    with pytest.raises(clone_mod.VoiceCloningError) as empty_exc:
        clone_mod.validate_reference_audio(b"", filename="empty.wav")
    assert empty_exc.value.code == "EMPTY_AUDIO"


def test_create_voice_and_multilingual_convert_and_stream(monkeypatch):
    captured = {"create": [], "convert": [], "stream": [], "deleted": []}

    class FakeVoiceCloningNamespace:
        async def create_voice(self, **kwargs):
            captured["create"].append(kwargs)
            return SimpleNamespace(
                status="success",
                data=SimpleNamespace(
                    voice_id="svc-test-1234",
                    status="ready",
                    reference_text="Hello, this is Lokesh.",
                    background_noise_removed=True,
                ),
            )

        async def convert(self, **kwargs):
            captured["convert"].append(kwargs)
            audio = b"ID3_CLONED_" + kwargs["language_code"].encode("ascii")
            return SimpleNamespace(
                audio_b64=base64.b64encode(audio).decode("ascii"),
                audio=base64.b64encode(audio).decode("ascii"),
                request_id="req-vc-1",
                audio_duration=1.25,
            )

        async def convert_stream(self, **kwargs):
            captured["stream"].append(kwargs)
            yield b"chunk-1-"
            yield b"chunk-2"

        async def list_voices(self):
            return SimpleNamespace(
                status="success",
                data=SimpleNamespace(
                    voices=[
                        SimpleNamespace(
                            voice_id="svc-test-1234",
                            name="Lokesh Personal Voice",
                            language="en-IN",
                            status="ready",
                        )
                    ]
                ),
            )

        async def delete_voice(self, voice_id: str):
            captured["deleted"].append(voice_id)

    class FakeAsyncSarvamAI:
        def __init__(self, **_kwargs):
            self.voice_cloning = FakeVoiceCloningNamespace()

    monkeypatch.setattr(clone_mod, "AsyncSarvamAI", FakeAsyncSarvamAI)
    monkeypatch.setattr(clone_mod.settings, "SARVAM_API_KEY", "test-sarvam-key")

    async def _exercise():
        created = await clone_mod.create_cloned_voice(
            _make_wav_bytes(),
            voice_name="Lokesh Personal Voice",
            language="English",
            filename="lokesh_ref.wav",
            style="conversational",
            gender="male",
        )
        assert created.voice_id == "svc-test-1234"
        assert created.language_code == "en-IN"
        assert created.background_noise_removed is True
        assert captured["create"][0]["language"] == "en-IN"
        assert captured["create"][0]["remove_background_noise"] is True

        for lang_name, expected_bcp47, sample in [
            ("English", "en-IN", "Hello, welcome to HEITS AI."),
            ("Telugu", "te-IN", "నమస్కారం, నేను మీకు ఎలా సహాయపడగలను?"),
            ("Hindi", "hi-IN", "नमस्ते, मैं आपकी क्या सहायता कर सकता हूँ?"),
        ]:
            res = await clone_mod.synthesize_cloned_speech(
                sample,
                voice_id=created.voice_id,
                language=lang_name,
            )
            assert res.voice_id == "svc-test-1234"
            assert res.language_code == expected_bcp47
            assert res.media_type == "audio/mpeg"
            assert expected_bcp47.encode("ascii") in res.audio_bytes

        # Verify long text (>1000 chars) splits safely without violating Sarvam's cap
        long_text = ("HEITS AI supports grounded answers. " * 40).strip()
        long_res = await clone_mod.synthesize_cloned_speech(
            long_text, voice_id=created.voice_id, language="English"
        )
        assert len(long_res.audio_bytes) > 0
        assert all(len(call["text"]) <= 1000 for call in captured["convert"])

        # Streaming endpoint
        stream_chunks = []
        async for chunk in clone_mod.stream_cloned_speech(
            "Streaming test in cloned voice.",
            voice_id=created.voice_id,
            language="Telugu",
        ):
            stream_chunks.append(chunk)
        assert b"".join(stream_chunks) == b"chunk-1-chunk-2"
        assert captured["stream"][0]["language_code"] == "te-IN"

        listed = await clone_mod.list_cloned_voices()
        assert listed[0]["voice_id"] == "svc-test-1234"

        await clone_mod.delete_cloned_voice(created.voice_id)
        assert captured["deleted"] == ["svc-test-1234"]

    asyncio.run(_exercise())


def test_voice_cloning_error_mapping_and_missing_key(monkeypatch):
    monkeypatch.setattr(clone_mod.settings, "SARVAM_API_KEY", "")
    with pytest.raises(clone_mod.VoiceCloningError) as missing_exc:
        asyncio.run(clone_mod.list_cloned_voices())
    assert missing_exc.value.code == "SARVAM_API_KEY_MISSING"
    assert missing_exc.value.status_code == 503

    with pytest.raises(clone_mod.VoiceCloningError) as lang_exc:
        clone_mod.resolve_cloning_language_code("French")
    assert lang_exc.value.status_code == 400


@pytest.fixture()
def cloning_api_env():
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

    with TestingSessionLocal() as db:
        customer_user = auth_svc_mod.AuthService(db).register_customer(
            UserRegisterRequest(
                email="voice.customer@heits.local",
                full_name="Voice Customer",
                password="CustomerTest#2026!",
                phone="+919900011223",
                preferred_language="English",
            )
        )
        cust_token, _jti, _exp = create_access_token(
            user_id=customer_user.id,
            email=customer_user.email,
            role=customer_user.role,
            customer_id=customer_user.customer_id,
        )

    with AuthenticatedTestClient(app, admin_token) as admin_client:
        with AuthenticatedTestClient(app, cust_token) as cust_client:
            yield admin_client, cust_client, TestingSessionLocal

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_voice_profiles_crud_rbac_consent_activation_and_test_audio(cloning_api_env, monkeypatch):
    admin_client, cust_client, SessionFactory = cloning_api_env
    mock_state = {"seq": 0, "deleted": [], "converted": []}

    class FakeVoiceCloningNamespace:
        async def create_voice(self, **kwargs):
            mock_state["seq"] += 1
            return SimpleNamespace(
                status="success",
                data=SimpleNamespace(
                    voice_id=f"svc-mock-{mock_state['seq']}",
                    status="ready",
                    reference_text=f"Sample transcript {mock_state['seq']}",
                    background_noise_removed=True,
                ),
            )

        async def convert(self, **kwargs):
            mock_state["converted"].append(kwargs)
            audio = b"ID3_MOCK_" + kwargs["language_code"].encode("ascii")
            return SimpleNamespace(
                audio_b64=base64.b64encode(audio).decode("ascii"),
                audio=base64.b64encode(audio).decode("ascii"),
                request_id="req-mock-test",
                audio_duration=1.1,
            )

        async def delete_voice(self, voice_id: str):
            mock_state["deleted"].append(voice_id)

    class FakeAsyncSarvamAI:
        def __init__(self, **_kwargs):
            self.voice_cloning = FakeVoiceCloningNamespace()

    monkeypatch.setattr(clone_mod, "AsyncSarvamAI", FakeAsyncSarvamAI)
    monkeypatch.setattr(clone_mod.settings, "SARVAM_API_KEY", "mock-sarvam-key")

    # 1. RBAC enforcement: anonymous 401 and customer 403
    with TestClient(app) as anon_client:
        assert anon_client.get("/api/v1/voice-cloning/profiles").status_code == 401
    assert cust_client.get("/api/v1/voice-cloning/profiles").status_code == 403

    # 2. Explicit ownership/consent checkbox required
    no_consent = admin_client.post(
        "/api/v1/voice-cloning/profiles",
        data={
            "voice_name": "Lokesh Voice",
            "language": "English",
            "consent_confirmed": "false",
        },
        files={"file": ("lokesh.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert no_consent.status_code == 400
    assert no_consent.json()["error"]["code"] == "CONSENT_REQUIRED"

    # 3. Create two cloned voices; verify single active personal voice invariant
    c1 = admin_client.post(
        "/api/v1/voice-cloning/profiles",
        data={
            "voice_name": "Lokesh Primary",
            "language": "English",
            "consent_confirmed": "true",
            "activate_immediately": "true",
        },
        files={"file": ("lokesh_1.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert c1.status_code == 201
    p1 = c1.json()["profile"]
    assert p1["provider"] == "sarvam_voice_cloning"
    assert p1["provider_voice_id"] == "svc-mock-1"
    assert p1["is_active"] is True

    c2 = admin_client.post(
        "/api/v1/voice-cloning/profiles",
        data={
            "voice_name": "Lokesh Telugu Clip",
            "language": "Telugu",
            "consent_confirmed": "true",
            "activate_immediately": "true",
        },
        files={"file": ("lokesh_2.mp3", b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 32, "audio/mpeg")},
    )
    assert c2.status_code == 201
    p2 = c2.json()["profile"]
    assert p2["provider_voice_id"] == "svc-mock-2"
    assert p2["is_active"] is True

    # Only p2 is active in PostgreSQL now
    listed = admin_client.get("/api/v1/voice-cloning/profiles").json()
    assert listed["total"] == 2
    assert listed["active_voice_id"] == "svc-mock-2"
    active_flags = {item["id"]: item["is_active"] for item in listed["items"]}
    assert active_flags[p1["id"]] is False
    assert active_flags[p2["id"]] is True

    # Toggle activate/deactivate
    re_act = admin_client.post(
        f"/api/v1/voice-cloning/profiles/{p1['id']}/activate",
        json={"is_active": True},
    )
    assert re_act.status_code == 200
    assert re_act.json()["profile"]["is_active"] is True

    deact = admin_client.post(
        f"/api/v1/voice-cloning/profiles/{p1['id']}/activate",
        json={"is_active": False},
    )
    assert deact.status_code == 200
    assert deact.json()["profile"]["is_active"] is False

    # 4. Test English, Telugu, and Hindi playback via /test
    for lang, bcp47, txt in [
        ("English", "en-IN", "Testing English cloned output."),
        ("Telugu", "te-IN", "తెలుగు వాయిస్ పరీక్ష."),
        ("Hindi", "hi-IN", "हिंदी आवाज़ परीक्षण।"),
    ]:
        sample_res = admin_client.post(
            f"/api/v1/voice-cloning/profiles/{p1['id']}/test",
            json={"text": txt, "language": lang, "output_audio_codec": "mp3"},
        )
        assert sample_res.status_code == 200
        assert sample_res.headers["content-type"].startswith("audio/mpeg")
        assert sample_res.headers["x-voice-language"] == bcp47
        assert bcp47.encode("ascii") in sample_res.content

    # 5. Delete removes remote voice and PostgreSQL row
    del1 = admin_client.delete(f"/api/v1/voice-cloning/profiles/{p1['id']}")
    assert del1.status_code == 200
    del2 = admin_client.delete(f"/api/v1/voice-cloning/profiles/{p2['id']}")
    assert del2.status_code == 200
    assert mock_state["deleted"] == ["svc-mock-1", "svc-mock-2"]

    with SessionFactory() as db:
        assert db.query(VoiceProfile).count() == 0


def test_live_conversation_and_exotel_route_active_cloned_voice_with_bulbul_fallback(
    cloning_api_env, monkeypatch
):
    admin_client, _cust_client, SessionFactory = cloning_api_env
    from app.api.routes import voice_ws as voice_ws_mod

    clone_calls = []
    bulbul_calls = []

    async def fake_create_voice(self, **_kwargs):
        return SimpleNamespace(
            status="success",
            data=SimpleNamespace(
                voice_id="svc-live-cloned-99",
                status="ready",
                reference_text="My own cloned voice.",
                background_noise_removed=True,
            ),
        )

    class FakeVoiceCloningNamespace:
        create_voice = fake_create_voice

        async def convert_stream(self, **kwargs):
            clone_calls.append(("stream", kwargs["voice_id"], kwargs["language_code"]))
            if kwargs.get("text", "").startswith("FAIL_CLONE"):
                raise RuntimeError("transient clone error")
            yield b"ID3CLONE_" + kwargs["language_code"].encode("ascii")

        async def convert(self, **kwargs):
            clone_calls.append(("convert", kwargs["voice_id"], kwargs["language_code"]))
            if kwargs.get("text", "").startswith("FAIL_CLONE"):
                raise RuntimeError("transient clone error")
            audio = b"ID3CLONE_" + kwargs["language_code"].encode("ascii")
            return SimpleNamespace(
                audio_b64=base64.b64encode(audio).decode("ascii"),
                audio=base64.b64encode(audio).decode("ascii"),
                request_id="req-live",
                audio_duration=1.0,
            )

        async def delete_voice(self, _voice_id: str):
            return None

    async def fake_bulbul_tts(text, *, language="English", voice_id=None, **_kwargs):
        bulbul_calls.append((language, voice_id, text))
        return tts_mod.SarvamTtsResult(
            audio_bytes=b"ID3BULBUL_FALLBACK",
            media_type="audio/mpeg",
            provider="sarvam",
            voice_id="simran_en_customer",
            sample_rate=22050,
            latency_ms=5.0,
        )

    async def fake_stream_gemini(**kwargs):
        if "Telugu" in kwargs["system_prompt"]:
            yield "నమస్కారం, లోకేష్ బీటెక్ పూర్తి చేశారు."
        elif "Hindi" in kwargs["system_prompt"]:
            yield "नमस्ते, लोकेश ने बीटेक पूरा किया है।"
        elif "FALLBACK_TEST" in kwargs["query"]:
            yield "FAIL_CLONE fallback check."
        else:
            yield "Lokesh holds a B.Tech in Computer Science."

    class FakeAsyncSarvamAI:
        def __init__(self, **_kwargs):
            self.voice_cloning = FakeVoiceCloningNamespace()

    monkeypatch.setattr(clone_mod, "AsyncSarvamAI", FakeAsyncSarvamAI)
    monkeypatch.setattr(clone_mod.settings, "SARVAM_API_KEY", "mock-sarvam-key")
    monkeypatch.setattr(tts_mod.settings, "SARVAM_API_KEY", "mock-sarvam-key")
    monkeypatch.setattr(voice_ws_mod, "synthesize_sarvam_tts", fake_bulbul_tts)
    monkeypatch.setattr(tts_mod, "synthesize_sarvam_tts", fake_bulbul_tts)
    monkeypatch.setattr(voice_orch_mod, "stream_gemini_chat", fake_stream_gemini)
    monkeypatch.setattr(voice_orch_mod.settings, "GEMINI_API_KEY", "mock-gemini-key")
    monkeypatch.setattr(voice_ws_mod, "SessionLocal", SessionFactory)

    created = admin_client.post(
        "/api/v1/voice-cloning/profiles",
        data={
            "voice_name": "Lokesh Live Clone",
            "language": "English",
            "consent_confirmed": "true",
            "activate_immediately": "true",
        },
        files={"file": ("lokesh.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert created.status_code == 201
    profile_id = created.json()["profile"]["id"]

    # 1. Status & REST /voice/tts use active cloned voice without Bulbul
    st = admin_client.get("/api/v1/voice/status").json()
    assert st["tts"]["cloned_voice_active"] is True
    assert st["tts"]["active_cloned_voice"]["voice_id"] == "svc-live-cloned-99"

    tts_res = admin_client.post(
        "/api/v1/voice/tts",
        json={"text": "Testing Hindi REST cloned TTS.", "language": "Hindi", "voice_id": "simran_en_customer"},
    )
    assert tts_res.status_code == 200
    assert tts_res.headers["x-tts-provider"] == "sarvam_voice_cloning"
    assert tts_res.headers["x-tts-voice-id"] == "svc-live-cloned-99"
    assert len(bulbul_calls) == 0

    # 2. Live WebSocket EN / TE / HI + fallback + timing metrics
    with admin_client.websocket_connect("/ws/voice?language=English&tts_provider=sarvam&stream=1") as ws:
        started = ws.receive_json()
        assert started["tts"]["cloned_voice_active"] is True

        for utt_id, lang, query, expected_bcp47 in [
            ("utt-clone-en", "English", "What is Lokesh qualification?", "en-IN"),
            ("utt-clone-te", "Telugu", "లోకేష్ అర్హత ఏమిటి?", "te-IN"),
            ("utt-clone-hi", "Hindi", "लोकेश की योग्यता क्या है?", "hi-IN"),
        ]:
            ws.send_json({"type": "user_message", "utterance_id": utt_id, "text": query, "language": lang, "stream": True})
            evs = []
            while True:
                msg = ws.receive_json()
                evs.append(msg)
                if msg.get("type") in {"tts_stream_end", "error"}:
                    break
            chunk_ev = next(e for e in evs if e.get("type") == "tts_audio_chunk")
            assert chunk_ev["tts_provider"] == "sarvam_voice_cloning"
            assert chunk_ev["voice_id"] == "svc-live-cloned-99"
            assert expected_bcp47.encode("ascii") in base64.b64decode(chunk_ev["audio_base64"])
            ai_ev = next(e for e in evs if e.get("type") == "ai_response")
            assert ai_ev["tts_provider"] == "sarvam_voice_cloning"
            assert ai_ev["cloned_voice_active"] is True
            assert ai_ev["metrics"]["first_audio_chunk_ms"] is not None
            assert ai_ev["metrics"]["llm_first_token_ms"] is not None

        assert len(bulbul_calls) == 0

        # Trigger automatic Bulbul fallback when clone synthesis fails
        ws.send_json({"type": "user_message", "utterance_id": "utt-clone-fb", "text": "FALLBACK_TEST", "language": "English", "stream": True})
        fb_evs = []
        while True:
            msg = ws.receive_json()
            fb_evs.append(msg)
            if msg.get("type") in {"tts_stream_end", "error"}:
                break
        fb_ai = next(e for e in fb_evs if e.get("type") == "ai_response")
        assert fb_ai["tts_provider"] == "sarvam"
        assert fb_ai["cloned_fallback_used"] is True
        assert len(bulbul_calls) == 1

    # 3. Exotel synthesizer uses cloned voice when cloned_voice_id is passed
    monkeypatch.setattr(call_orch_mod, "mp3_to_exotel_pcm", lambda _b, **_kw: b"\x01\x02" * 320)
    exo_chunks = asyncio.run(
        call_orch_mod.synthesize_exotel_chunks(
            "Hello caller from Exotel",
            language="Telugu",
            cloned_voice_id="svc-live-cloned-99",
        )
    )
    assert len(exo_chunks) >= 1
    assert ("stream", "svc-live-cloned-99", "te-IN") in clone_calls

    admin_client.delete(f"/api/v1/voice-cloning/profiles/{profile_id}")
