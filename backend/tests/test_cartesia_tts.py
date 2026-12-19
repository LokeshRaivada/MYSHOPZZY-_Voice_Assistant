"""Unit tests for Cartesia Sonic TTS, provider-scoped caching, and Sarvam Pooja fallback."""

import base64
import json
import struct
import uuid
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from app.api.routes import voice_ws
from app.core.config import Settings, settings
from app.services import cartesia_tts_service, sarvam_tts_service
from app.services.cartesia_tts_service import (
    CartesiaTtsError,
    collect_prewarm_clips_for_voice,
    get_cached_cartesia_wav,
    get_cartesia_tts_status,
    pregenerate_cartesia_voice_cache,
    stream_cartesia_tts_websocket,
    synthesize_cartesia_tts,
)
from app.services.sarvam_tts_service import SarvamTtsResult, build_tts_disk_cache_path


def _fake_pcm16_tone(samples: int = 2400) -> bytes:
    return b"".join(struct.pack("<h", 900 if (i % 40) < 20 else -900) for i in range(samples))


def test_cartesia_config_defaults_and_key_redaction(monkeypatch):
    fresh = Settings()
    assert fresh.TTS_PROVIDER == "sarvam"
    assert fresh.AGENT_NAME == "Kavitha"
    assert fresh.CARTESIA_MODEL == "sonic-3.6"
    assert fresh.CARTESIA_VOICE_ID == "f786b574-daa5-4673-aa0c-cbe3e8534c02"
    assert fresh.CARTESIA_LANGUAGE == "te"

    secret_val = "sk_test_cartesia_secret_do_not_expose"
    monkeypatch.setattr(settings, "CARTESIA_API_KEY", secret_val)
    status_meta = get_cartesia_tts_status()
    assert status_meta["configured"] is True
    assert status_meta["ready"] is True
    assert status_meta["provider"] == "cartesia"
    assert status_meta["model"] == "sonic-3.6"
    assert secret_val not in json.dumps(status_meta)


def test_disk_cache_keys_isolated_by_provider_model_and_voice(tmp_path, monkeypatch):
    monkeypatch.setattr(sarvam_tts_service, "_TTS_DISK_CACHE_DIR", tmp_path)
    p_sarvam = build_tts_disk_cache_path(
        provider="sarvam",
        model="bulbul:v4-flash",
        voice_id="kavitha_te_conversation",
        clean_text="Hello sir",
        validated="Telugu",
        sample_rate=22050,
    )
    p_cartesia = build_tts_disk_cache_path(
        provider="cartesia",
        model="sonic-3.6",
        voice_id="f786b574-daa5-4673-aa0c-cbe3e8534c02",
        clean_text="Hello sir",
        validated="Telugu:te",
        sample_rate=22050,
    )
    p_cartesia_alt_model = build_tts_disk_cache_path(
        provider="cartesia",
        model="sonic-3.5",
        voice_id="f786b574-daa5-4673-aa0c-cbe3e8534c02",
        clean_text="Hello sir",
        validated="Telugu:te",
        sample_rate=22050,
    )
    assert p_sarvam.name.startswith("sarvam_")
    assert p_cartesia.name.startswith("cartesia_")
    assert len({p_sarvam.name, p_cartesia.name, p_cartesia_alt_model.name}) == 3


@pytest.mark.asyncio
async def test_cartesia_ws_sentence_streaming_and_8khz_telephony_format(monkeypatch):
    sent_payloads = []
    pcm_chunk = _fake_pcm16_tone(1600)

    class FakeWsConn:
        def __init__(self):
            self._incoming = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send(self, data: str):
            payload = json.loads(data)
            sent_payloads.append(payload)
            ctx_id = payload["context_id"]
            self._incoming.append(
                json.dumps(
                    {
                        "type": "chunk",
                        "data": base64.b64encode(pcm_chunk).decode("ascii"),
                        "done": False,
                        "context_id": ctx_id,
                    }
                )
            )
            self._incoming.append(
                json.dumps(
                    {
                        "type": "done",
                        "done": True,
                        "context_id": ctx_id,
                    }
                )
            )

        def __aiter__(self):
            return self

        async def __anext__(self):
            while not self._incoming:
                import asyncio
                await asyncio.sleep(0.01)
            return self._incoming.pop(0)

    monkeypatch.setattr(settings, "CARTESIA_API_KEY", "sk_test_cartesia")
    monkeypatch.setattr(
        cartesia_tts_service.websockets,
        "connect",
        lambda *args, **kwargs: FakeWsConn(),
    )

    async def _segs():
        yield "Hello sir, నేను Kavitha మాట్లాడుతున్నా."
        yield "మీకు website ఉందా?"

    out_chunks = []
    async for pcm_b, mt, vid in stream_cartesia_tts_websocket(
        _segs(),
        language="Telugu",
        voice_id="f786b574-daa5-4673-aa0c-cbe3e8534c02",
        model="sonic-3.6",
        sample_rate=8000,
    ):
        out_chunks.append((pcm_b, mt, vid))

    assert len(out_chunks) == 2
    assert all(mt == "audio/pcm" for _, mt, _ in out_chunks)
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["model_id"] == "sonic-3.6"
    assert sent_payloads[0]["voice"] == {"mode": "id", "id": "f786b574-daa5-4673-aa0c-cbe3e8534c02"}
    assert sent_payloads[0]["language"] == "te"
    assert sent_payloads[0]["output_format"] == {
        "container": "raw",
        "encoding": "pcm_s16le",
        "sample_rate": 8000,
    }


@pytest.mark.asyncio
async def test_synthesize_cartesia_tts_returns_wav_and_8khz_pcm(monkeypatch):
    pcm_chunk = _fake_pcm16_tone(2000)

    async def _fake_ws(text_segments, **kwargs):
        async for _ in text_segments:
            yield pcm_chunk, "audio/pcm", kwargs.get("voice_id") or settings.CARTESIA_VOICE_ID

    cartesia_tts_service._MEMORY_CACHE.clear()
    monkeypatch.setattr(cartesia_tts_service, "stream_cartesia_tts_websocket", _fake_ws)

    wav_res = await synthesize_cartesia_tts(
        "Pro plan year కి ₹1,999 మాత్రమే sir.",
        language="Telugu",
        output_format="wav",
        sample_rate=22050,
        use_cache=False,
    )
    assert wav_res.provider == "cartesia"
    assert wav_res.media_type == "audio/wav"
    assert wav_res.audio_bytes[:4] == b"RIFF"

    pcm_res = await synthesize_cartesia_tts(
        "Hello sir",
        language="English",
        output_format="pcm",
        sample_rate=8000,
        use_cache=False,
    )
    assert pcm_res.media_type == "audio/pcm"
    assert pcm_res.sample_rate == 8000
    assert not pcm_res.audio_bytes.startswith(b"RIFF")


@pytest.mark.asyncio
async def test_live_streaming_turn_uses_cartesia_and_falls_back_to_sarvam_pooja(monkeypatch):
    conv_id = uuid.uuid4()
    app_cfg = MagicMock(
        memory_enabled=False,
        redis_session_ttl_mins=30,
        memory_window_turns=6,
        speech_pace=1.0,
    )

    class FakeSettingsSvc:
        def __init__(self, _db):
            pass

        def get_cached_default(self):
            return app_cfg

    monkeypatch.setattr(voice_ws, "SessionLocal", lambda: MagicMock())
    monkeypatch.setattr(voice_ws, "SettingsService", FakeSettingsSvc)
    monkeypatch.setattr(voice_ws, "resolve_active_cloned_voice", lambda _db: None)
    monkeypatch.setattr(voice_ws, "get_sarvam_tts_status", lambda **_kw: {"ready": True})
    monkeypatch.setattr(voice_ws, "get_cartesia_tts_status", lambda: {"ready": True, "provider": "cartesia"})

    async def _persist_noop(**_kw):
        return uuid.uuid4()

    monkeypatch.setattr(voice_ws, "_persist_turn_messages", _persist_noop)

    async def _fake_stream_llm(*_args, **_kwargs):
        yield {
            "event": "rag_ready",
            "mode": "gemini",
            "model": "gemini-2.5-flash",
            "language": "Telugu",
            "bcp47": "te-IN",
            "grounded": True,
            "intent_route": "sales",
            "response_mode": "short",
            "call_stage": 3,
            "stage_label": "STAGE_3_BUSINESS",
            "customer_profile": {},
            "used_chunks": [],
            "rag_used": False,
            "general_knowledge_used": False,
            "escalation_status": "none",
            "rag_ms": 5.0,
            "sources": [],
        }
        yield {"event": "delta", "text": "అవునా sir, రోజుకి ఎన్ని orders వస్తుంటాయి?"}
        yield {
            "event": "complete",
            "text": "అవునా sir, రోజుకి ఎన్ని orders వస్తుంటాయి?",
            "mode": "gemini",
            "model": "gemini-2.5-flash",
            "language": "Telugu",
            "bcp47": "te-IN",
            "grounded": True,
            "rag_ms": 5.0,
            "llm_ms": 40.0,
            "sources": [],
            "total_chunks_searched": 0,
        }

    monkeypatch.setattr(voice_ws, "stream_assistant_response", _fake_stream_llm)

    # 1. Happy path: Cartesia WS streams WAV chunks cleanly
    pcm_chunk = _fake_pcm16_tone(12000)

    async def _good_cartesia_ws(text_segments, **_kwargs):
        async for _ in text_segments:
            yield pcm_chunk, "audio/pcm", settings.CARTESIA_VOICE_ID

    monkeypatch.setattr(voice_ws, "stream_cartesia_tts_websocket", _good_cartesia_ws)

    sent_ok = []

    async def _send_ok(msg):
        sent_ok.append(msg)

    await voice_ws._execute_streaming_query(
        safe_send=_send_ok,
        is_cancelled=lambda: False,
        conversation_id=conv_id,
        customer_scope_id=None,
        user_text="మాది clothing business sir",
        requested_language="Telugu",
        resolved_language="Telugu",
        detected_code="te-IN",
        active_tts_provider="cartesia",
        active_voice_id=settings.CARTESIA_VOICE_ID,
        utterance_id="utt-cart-1",
        turn_seq=1,
        turn_started_at=0.0,
    )
    ok_audio = [m for m in sent_ok if m.get("type") == "tts_audio_chunk"]
    assert ok_audio
    assert ok_audio[0]["tts_provider"] == "cartesia"
    assert ok_audio[0]["media_type"] == "audio/wav"

    # 2. Failure / timeout path: Cartesia WS raises -> automatically falls back to Sarvam Pooja
    async def _failing_cartesia_ws(text_segments, **_kwargs):
        if False:
            yield b"", "audio/pcm", ""
        raise CartesiaTtsError("CARTESIA_TTS_TIMEOUT", "Timed out", status_code=504)

    async def _failing_cartesia_rest(*_a, **_kw):
        raise CartesiaTtsError("CARTESIA_TTS_TIMEOUT", "Timed out", status_code=504)

    pooja_calls = []

    async def _fallback_sarvam_pooja(text, **kwargs):
        pooja_calls.append((text, kwargs.get("voice_id")))
        return SarvamTtsResult(
            audio_bytes=b"RIFF" + b"\x00" * 100,
            media_type="audio/wav",
            provider="sarvam",
            voice_id=kwargs.get("voice_id") or settings.SARVAM_TTS_SPEAKER_TE,
            sample_rate=22050,
            latency_ms=25.0,
        )

    monkeypatch.setattr(voice_ws, "stream_cartesia_tts_websocket", _failing_cartesia_ws)
    monkeypatch.setattr(voice_ws, "synthesize_cartesia_tts", _failing_cartesia_rest)
    monkeypatch.setattr(voice_ws, "synthesize_sarvam_tts", _fallback_sarvam_pooja)

    sent_fb = []

    async def _send_fb(msg):
        sent_fb.append(msg)

    await voice_ws._execute_streaming_query(
        safe_send=_send_fb,
        is_cancelled=lambda: False,
        conversation_id=conv_id,
        customer_scope_id=None,
        user_text="మాది clothing business sir",
        requested_language="Telugu",
        resolved_language="Telugu",
        detected_code="te-IN",
        active_tts_provider="cartesia",
        active_voice_id=settings.CARTESIA_VOICE_ID,
        utterance_id="utt-cart-2",
        turn_seq=2,
        turn_started_at=0.0,
    )
    fb_audio = [m for m in sent_fb if m.get("type") == "tts_audio_chunk"]
    assert fb_audio
    assert fb_audio[0]["tts_provider"] == "sarvam"
    assert fb_audio[0]["voice_id"] == settings.SARVAM_TTS_SPEAKER_TE
    assert pooja_calls and pooja_calls[0][1] == settings.SARVAM_TTS_SPEAKER_TE


def test_combined_tts_status_preserves_ambience_compatibility(monkeypatch):
    monkeypatch.setattr(settings, "TTS_PROVIDER", "cartesia")
    monkeypatch.setattr(
        voice_ws,
        "get_sarvam_tts_status",
        lambda **_kw: {
            "provider": "sarvam",
            "configured_provider": "sarvam",
            "model": "bulbul:v4-flash",
            "ready": True,
            "cloned_voice_active": False,
        },
    )
    monkeypatch.setattr(
        voice_ws,
        "get_cartesia_tts_status",
        lambda: {"provider": "cartesia", "ready": True, "model": "sonic-3.6"},
    )
    combined = voice_ws._build_combined_tts_status()
    assert combined["provider"] == "cartesia"
    assert combined["sarvam_ready"] is True
    assert combined["cartesia_ready"] is True
    assert voice_ws.get_ambience_config()["enabled"] is True


def test_prewarm_clip_list_covers_required_katie_clips_with_pooja_name():
    clips = collect_prewarm_clips_for_voice()
    joined = "\n".join(text for text, _lang in clips)
    assert "Kavitha" in joined
    assert "ఒక్క నిమిషం sir" in joined
    assert "network కొంచెం slow గా ఉంది" in joined
    assert "Pro లోనే online store" in joined
    assert len([t for t, _ in clips if "నిమిషాల్లోనే" in t]) >= 5


@pytest.mark.asyncio
async def test_pregenerate_cartesia_voice_cache_counts_synthesized_characters(monkeypatch, tmp_path):
    monkeypatch.setattr(sarvam_tts_service, "_TTS_DISK_CACHE_DIR", tmp_path)
    monkeypatch.setattr(cartesia_tts_service, "_MEMORY_CACHE", {})
    wav_payload = b"RIFF" + b"\x00" * 60 + _fake_pcm16_tone(400)

    async def _fake_synth(text, **kwargs):
        return cartesia_tts_service.CartesiaTtsResult(
            audio_bytes=wav_payload,
            media_type="audio/wav",
            provider="cartesia",
            model=kwargs.get("model") or "sonic-3.6",
            voice_id=kwargs.get("voice_id") or settings.CARTESIA_VOICE_ID,
            sample_rate=22050,
            latency_ms=10.0,
            first_audio_ms=10.0,
            cached=False,
        )

    monkeypatch.setattr(cartesia_tts_service, "synthesize_cartesia_tts", _fake_synth)
    summary = await pregenerate_cartesia_voice_cache(
        voice_id="f786b574-daa5-4673-aa0c-cbe3e8534c02",
        model="sonic-3.6",
        force_regenerate=True,
    )
    assert summary["errors"] == []
    assert summary["synthesized_count"] == summary["total_clips"]
    assert summary["chars_synthesized"] > 0
    assert list(tmp_path.glob("cartesia_*.wav"))
    assert not voice_ws._is_sarvam_speaker_id("f786b574-daa5-4673-aa0c-cbe3e8534c02")
    assert voice_ws._is_sarvam_speaker_id("kavitha_te_conversation")
    assert callable(get_cached_cartesia_wav)


@pytest.mark.asyncio
async def test_warm_cartesia_session_reconnects_and_times_out_at_1_5s(monkeypatch):
    import asyncio
    from app.services.cartesia_tts_service import CartesiaStreamingSession

    pcm_chunk = _fake_pcm16_tone(1200)
    attempts = 0

    class ClosedFirstWs:
        state = type("State", (), {"name": "OPEN"})()
        closed = False

        async def send(self, _data: str):
            raise cartesia_tts_service.websockets.exceptions.ConnectionClosed(None, None)

        async def close(self):
            self.closed = True

    class GoodSecondWs:
        state = type("State", (), {"name": "OPEN"})()
        closed = False

        def __init__(self):
            self._frames = []

        async def send(self, data: str):
            payload = json.loads(data)
            ctx_id = payload["context_id"]
            if "stall" in payload["transcript"]:
                return
            self._frames = [
                json.dumps({"type": "chunk", "data": base64.b64encode(pcm_chunk).decode("ascii"), "context_id": ctx_id}),
                json.dumps({"type": "done", "done": True, "context_id": ctx_id}),
            ]

        async def recv(self):
            if self._frames:
                return self._frames.pop(0)
            await asyncio.sleep(5.0)
            return ""

        async def close(self):
            self.closed = True

    async def _fake_connect(*_a, **_kw):
        nonlocal attempts
        attempts += 1
        return ClosedFirstWs() if attempts == 1 else GoodSecondWs()

    monkeypatch.setattr(settings, "CARTESIA_API_KEY", "sk_test_cartesia")
    monkeypatch.setattr(cartesia_tts_service.websockets, "connect", _fake_connect)

    sess = CartesiaStreamingSession(sample_rate=48000)
    events = []
    async for kind, data, _ctx, _sp in sess.stream_sentence_events("Hello sir"):
        events.append((kind, len(data)))

    assert attempts == 2
    assert events == [("audio", len(pcm_chunk)), ("done", 0)]

    with pytest.raises(CartesiaTtsError) as exc_info:
        async for _ in sess.stream_sentence_events("stall sentence", stall_timeout_seconds=0.15):
            pass
    assert exc_info.value.code == "CARTESIA_TTS_STALL"
    await sess.close()
