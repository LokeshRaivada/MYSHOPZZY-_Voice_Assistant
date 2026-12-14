"""Comprehensive tests for Gemini API error classification, controlled retries, telemetry, and graceful fallbacks."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.main import app
from app.services import gemini_service as gem_mod
from app.services import voice_orchestrator as orch_mod
from app.services.telephony import call_audio_service as audio_svc
from app.services.telephony import exotel_provider as exotel_mod
from app.websocket import call_ws as call_ws_mod
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials


class _FakeApiError(Exception):
    def __init__(self, code: int, message: str, headers: dict | None = None) -> None:
        self.code = code
        self.status_code = code
        self.response = SimpleNamespace(headers=headers or {"x-request-id": "req-hdr-123"})
        super().__init__(message)


@pytest.fixture()
def ws_test_client(monkeypatch):
    from app.api.routes import voice_ws as voice_ws_mod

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

    def _override_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    monkeypatch.setattr(voice_ws_mod, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(call_ws_mod, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)
    with AuthenticatedTestClient(app, admin_token) as client:
        yield client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.mark.asyncio
async def test_gemini_error_classification_retries_and_redacted_logging(monkeypatch, caplog):
    sleep_calls = []

    async def fake_sleep(sec):
        sleep_calls.append(sec)

    monkeypatch.setattr(gem_mod.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(gem_mod.settings, "GEMINI_API_KEY", "AQ.SecretTestKey1234567890ABCD")
    monkeypatch.setattr(gem_mod.settings, "GEMINI_MODEL", "gemini-2.5-flash")
    # Even if misconfigured > 2, controlled retry limit must cap at 2 retries (3 total attempts)
    monkeypatch.setattr(gem_mod.settings, "GEMINI_MAX_RETRIES", 5)

    # 1. 429 Quota exhausted -> NO retry, distinct GEMINI_QUOTA_EXCEEDED
    calls = {"n": 0}

    class QuotaModels:
        async def generate_content_stream(self, **_kwargs):
            calls["n"] += 1
            raise _FakeApiError(
                429,
                "429 RESOURCE_EXHAUSTED: You exceeded your current quota for AQ.SecretTestKey1234567890ABCD, check your billing.",
            )

    monkeypatch.setattr(
        gem_mod.genai,
        "Client",
        lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=QuotaModels())),
    )
    gem_mod._CLIENT_CACHE.clear()
    with caplog.at_level("WARNING", logger="heits.gemini"):
        with pytest.raises(gem_mod.GeminiServiceError) as exc_q:
            async for _ in gem_mod.stream_gemini_chat(
                system_prompt="s", context_text="", history=[], query="SECRET_CUSTOMER_PII_NAME_999"
            ):
                pass
    assert exc_q.value.code == "GEMINI_QUOTA_EXCEEDED"
    assert exc_q.value.status_code == 429
    assert exc_q.value.failure_reason == "quota_exceeded"
    assert exc_q.value.request_id and "req-hdr-123" in exc_q.value.request_id
    assert calls["n"] == 1
    assert sleep_calls == []
    assert "AQ.SecretTestKey" not in caplog.text
    assert "SECRET_CUSTOMER_PII_NAME_999" not in caplog.text

    # 2. 429 Transient rate limit -> max 2 retries (3 calls total) with exponential backoff
    caplog.clear()
    calls["n"] = 0
    sleep_calls.clear()

    class RateLimitModels:
        async def generate_content_stream(self, **_kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise _FakeApiError(429, "429 Too Many Requests: RPM rate limit exceeded")

            async def _ok():
                yield SimpleNamespace(text="Recovered after 429 backoff.")

            return _ok()

    monkeypatch.setattr(
        gem_mod.genai,
        "Client",
        lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=RateLimitModels())),
    )
    gem_mod._CLIENT_CACHE.clear()
    chunks = [
        d
        async for d in gem_mod.stream_gemini_chat(
            system_prompt="s", context_text="", history=[], query="hi"
        )
    ]
    assert "".join(chunks) == "Recovered after 429 backoff."
    assert calls["n"] == 3
    assert len(sleep_calls) == 2
    assert sleep_calls[1] > sleep_calls[0]

    # 3. 503 Unavailable -> max 2 retries + unary fallback attempt -> GEMINI_SERVER_ERROR
    caplog.clear()
    calls = {"stream": 0, "unary": 0}
    sleep_calls.clear()

    class Busy503Models:
        async def generate_content_stream(self, **_kwargs):
            calls["stream"] += 1
            raise _FakeApiError(503, "503 UNAVAILABLE: This model is currently experiencing high demand.")

        async def generate_content(self, **_kwargs):
            calls["unary"] += 1
            raise _FakeApiError(503, "503 UNAVAILABLE: still busy")

    monkeypatch.setattr(
        gem_mod.genai,
        "Client",
        lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=Busy503Models())),
    )
    gem_mod._CLIENT_CACHE.clear()
    with caplog.at_level("WARNING", logger="heits.gemini"):
        with pytest.raises(gem_mod.GeminiServiceError) as exc_503:
            async for _ in gem_mod.stream_gemini_chat(
                system_prompt="s", context_text="", history=[], query="hi"
            ):
                pass
    assert exc_503.value.code == "GEMINI_SERVER_ERROR"
    assert exc_503.value.status_code == 503
    assert exc_503.value.failure_reason == "service_unavailable"
    assert calls["stream"] == 3
    assert calls["unary"] == 1
    assert len(sleep_calls) == 2
    assert "status=503" in caplog.text
    assert "reason=service_unavailable" in caplog.text
    assert "model=gemini-2.5-flash" in caplog.text
    assert "latency_ms=" in caplog.text

    # 4. 504 Timeout / asyncio.TimeoutError -> max 2 retries, distinct GEMINI_TIMEOUT
    calls["stream"] = 0
    sleep_calls.clear()

    class TimeoutModels:
        async def generate_content_stream(self, **_kwargs):
            calls["stream"] += 1
            raise _FakeApiError(504, "504 DEADLINE_EXCEEDED: Request timeout")

        async def generate_content(self, **_kwargs):
            return SimpleNamespace(text="Unary timeout recovery")

    monkeypatch.setattr(
        gem_mod.genai,
        "Client",
        lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=TimeoutModels())),
    )
    gem_mod._CLIENT_CACHE.clear()
    out_504 = [
        d
        async for d in gem_mod.stream_gemini_chat(
            system_prompt="s", context_text="", history=[], query="hi"
        )
    ]
    assert "".join(out_504) == "Unary timeout recovery"
    assert calls["stream"] == 3
    assert len(sleep_calls) == 2

    # 5. 400 Invalid request -> NO retry, logged cleanly as GEMINI_INVALID_REQUEST
    caplog.clear()
    calls["stream"] = 0
    sleep_calls.clear()

    class BadRequestModels:
        async def generate_content_stream(self, **_kwargs):
            calls["stream"] += 1
            raise _FakeApiError(400, "400 INVALID_ARGUMENT: Invalid max_output_tokens")

    monkeypatch.setattr(
        gem_mod.genai,
        "Client",
        lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=BadRequestModels())),
    )
    gem_mod._CLIENT_CACHE.clear()
    with caplog.at_level("WARNING", logger="heits.gemini"):
        with pytest.raises(gem_mod.GeminiServiceError) as exc_400:
            async for _ in gem_mod.stream_gemini_chat(
                system_prompt="s", context_text="", history=[], query="hi"
            ):
                pass
    assert exc_400.value.code == "GEMINI_INVALID_REQUEST"
    assert exc_400.value.status_code == 400
    assert exc_400.value.failure_reason == "invalid_request"
    assert calls["stream"] == 1
    assert sleep_calls == []
    assert "status=400" in caplog.text

    # 6. 401 Auth error & 403 Permission error -> NO retry
    for status_num, expected_code, msg in (
        (401, "INVALID_GEMINI_API_KEY", "401 UNAUTHENTICATED: API key not valid"),
        (403, "GEMINI_PERMISSION_DENIED", "403 PERMISSION_DENIED: Generative Language API disabled"),
    ):
        calls["stream"] = 0
        sleep_calls.clear()

        class AuthModels:
            async def generate_content_stream(self, **_kwargs):
                calls["stream"] += 1
                raise _FakeApiError(status_num, msg)

        monkeypatch.setattr(
            gem_mod.genai,
            "Client",
            lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=AuthModels())),
        )
        gem_mod._CLIENT_CACHE.clear()
        with pytest.raises(gem_mod.GeminiServiceError) as exc_auth:
            async for _ in gem_mod.stream_gemini_chat(
                system_prompt="s", context_text="", history=[], query="hi"
            ):
                pass
        assert exc_auth.value.code == expected_code
        assert exc_auth.value.status_code == status_num
        assert calls["stream"] == 1
        assert sleep_calls == []


def test_ws_voice_gemini_error_payloads_and_non_fabricated_fallback(ws_test_client, monkeypatch):
    mode_state = {"error": None}

    async def fake_stream_gemini(**_kwargs):
        err = mode_state["error"]
        if err is not None:
            raise err
        yield "Hello sir, MyShopzzy Pro plan is 1,999 rupees per year."

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", fake_stream_gemini)
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "AQ.SecretTestKey1234567890ABCD")
    monkeypatch.setattr(orch_mod.settings, "GEMINI_MODEL", "gemini-2.5-flash")

    scenarios = [
        (
            gem_mod.GeminiServiceError(
                "GEMINI_QUOTA_EXCEEDED",
                "Google Gemini API quota is exhausted (429).",
                status_code=429,
                request_id="req-q-1",
                model="gemini-2.5-flash",
                failure_reason="quota_exceeded",
                latency_ms=112.4,
            ),
            False,
        ),
        (
            gem_mod.GeminiServiceError(
                "GEMINI_RATE_LIMITED",
                "Google Gemini rate limit reached (429).",
                status_code=429,
                request_id="req-r-1",
                model="gemini-2.5-flash",
                failure_reason="rate_limited",
                latency_ms=410.0,
            ),
            True,
        ),
        (
            gem_mod.GeminiServiceError(
                "GEMINI_SERVER_ERROR",
                "Google Gemini temporarily overloaded (503).",
                status_code=503,
                request_id="req-503-1",
                model="gemini-2.5-flash",
                failure_reason="service_unavailable",
                latency_ms=1205.2,
            ),
            True,
        ),
        (
            gem_mod.GeminiServiceError(
                "GEMINI_TIMEOUT",
                "Google Gemini timed out (504).",
                status_code=504,
                request_id="req-504-1",
                model="gemini-2.5-flash",
                failure_reason="request_timeout",
                latency_ms=12000.0,
            ),
            True,
        ),
        (
            gem_mod.GeminiServiceError(
                "INVALID_GEMINI_API_KEY",
                "Google Gemini authentication failed (401).",
                status_code=401,
                request_id="req-401-1",
                model="gemini-2.5-flash",
                failure_reason="authentication_failed",
                latency_ms=95.0,
            ),
            False,
        ),
    ]

    with ws_test_client.websocket_connect("/ws/voice?language=Telugu&stream=1") as ws:
        started = ws.receive_json()
        assert started["type"] == "session_started"

        for idx, (err_obj, expected_recoverable) in enumerate(scenarios, start=1):
            mode_state["error"] = err_obj
            ws.send_json(
                {
                    "type": "user_message",
                    "utterance_id": f"utt-err-{idx}",
                    "text": "Pro plan price ఎంత?",
                    "stream": True,
                }
            )
            ev = ws.receive_json()
            while ev.get("type") != "error":
                ev = ws.receive_json()
            assert ev["code"] == err_obj.code
            assert ev["status_code"] == err_obj.status_code
            assert ev["request_id"] == err_obj.request_id
            assert ev["model"] == "gemini-2.5-flash"
            assert ev["failure_reason"] == err_obj.failure_reason
            assert ev["recoverable"] is expected_recoverable
            assert ev["fallback_text"]
            assert "1,999" not in ev["fallback_text"]
            assert "MyShopzzy team" in ev["fallback_text"]

        mode_state["error"] = None
        ws.send_json(
            {
                "type": "user_message",
                "utterance_id": "utt-recover-ok",
                "text": "Now try again",
                "stream": True,
            }
        )
        got_ai = False
        while True:
            ev = ws.receive_json()
            if ev.get("type") == "ai_response":
                got_ai = True
                assert "one thousand nine hundred" in ev["text"].lower() and "1,999" not in ev["text"]
                break
        assert got_ai is True


def test_exotel_call_speaks_truthful_fallback_on_gemini_503(ws_test_client, monkeypatch):
    monkeypatch.setattr(exotel_mod.settings, "EXOTEL_API_KEY", None)
    monkeypatch.setattr(exotel_mod.settings, "EXOTEL_API_TOKEN", None)
    monkeypatch.setattr(exotel_mod.settings, "EXOTEL_WEBHOOK_TOKEN", None)

    spoken_texts: list[str] = []

    async def fake_transcribe(pcm_bytes, *, sample_rate=8000, language="English"):
        return "Pro plan price enti?"

    async def fake_synth_chunks(text, *, language="English", target_sample_rate=8000, **_kwargs):
        spoken_texts.append(text)
        pcm = (400 * np.ones(1600, dtype="<i2")).tobytes()
        return [audio_svc.encode_pcm_base64(c) for c in audio_svc.chunk_pcm_for_exotel(pcm)]

    async def fake_gemini_503(**_kwargs):
        raise gem_mod.GeminiServiceError(
            "GEMINI_SERVER_ERROR",
            "503 UNAVAILABLE",
            status_code=503,
            request_id="req-exo-503",
            model="gemini-2.5-flash",
            failure_reason="service_unavailable",
            latency_ms=900.0,
        )

    monkeypatch.setattr(call_ws_mod, "transcribe_telephone_pcm", fake_transcribe)
    monkeypatch.setattr(call_ws_mod, "synthesize_exotel_chunks", fake_synth_chunks)
    monkeypatch.setattr(orch_mod, "generate_gemini_chat", fake_gemini_503)
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "AQ.SecretTestKey1234567890ABCD")

    speech_pcm = (4000.0 * np.sin(2 * np.pi * 440.0 * np.arange(3600) / 8000.0)).astype("<i2").tobytes()
    sil_pcm = np.zeros(5600, dtype="<i2").tobytes()

    with ws_test_client.websocket_connect("/ws/exotel/media?sample-rate=8000") as ws:
        ws.send_json({"event": "connected"})
        ws.send_json(
            {
                "event": "start",
                "sequence_number": 1,
                "stream_sid": "MZ_GEMINI_FB",
                "start": {"stream_sid": "MZ_GEMINI_FB", "call_sid": "CA_GEMINI_FB"},
            }
        )
        while True:
            ev = ws.receive_json()
            if ev.get("event") == "mark":
                break
        ws.send_json({"event": "mark", "stream_sid": "MZ_GEMINI_FB", "mark": {"name": "greeting"}})

        ws.send_json({"event": "media", "stream_sid": "MZ_GEMINI_FB", "media": {"payload": base64.b64encode(speech_pcm).decode("ascii")}})
        ws.send_json({"event": "media", "stream_sid": "MZ_GEMINI_FB", "media": {"payload": base64.b64encode(sil_pcm).decode("ascii")}})

        fallback_mark = False
        for _ in range(40):
            ev = ws.receive_json()
            if ev.get("event") == "mark" and str(ev.get("mark", {}).get("name", "")).startswith("fallback-"):
                fallback_mark = True
                break
        assert fallback_mark is True

    assert any("MyShopzzy team" in txt for txt in spoken_texts)
    assert not any("1,999" in txt for txt in spoken_texts)
