"""Cartesia Sonic WebSocket streaming and REST TTS service with provider-scoped disk cache."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
import websockets
from dotenv import dotenv_values

from app.core.config import BACKEND_ROOT, settings
from app.services.sarvam_tts_service import (
    build_tts_disk_cache_path,
    prepare_for_speech,
    trim_pcm_silence,
)
from app.services.telephony.call_audio_service import pcm_to_wav_bytes
from app.services.voice_orchestrator import SUPPORTED_LANGUAGES, validate_language

logger = logging.getLogger("heits.cartesia_tts")

CARTESIA_WS_URL = "wss://api.cartesia.ai/tts/websocket"
CARTESIA_REST_BASE_URL = "https://api.cartesia.ai"
CARTESIA_SUPPORTED_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)

CARTESIA_LANGUAGE_CODES: Dict[str, str] = {
    "English": "en",
    "Telugu": "te",
    "Hindi": "hi",
}

_MEMORY_CACHE: Dict[Tuple[str, str, str, int, str, float, str], bytes] = {}


def _normalize_cartesia_speed(speed: Optional[float] = None) -> float:
    """Resolve and clamp Cartesia generation_config.speed to supported [0.6, 1.5] range."""
    raw = settings.CARTESIA_SPEED if speed is None else speed
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = 0.8
    return round(max(0.6, min(1.5, val)), 2)


class CartesiaTtsError(Exception):
    """Structured error raised on Cartesia TTS failures."""

    def __init__(self, code: str, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass
class CartesiaTtsResult:
    audio_bytes: bytes
    media_type: str
    provider: str
    model: str
    voice_id: str
    sample_rate: int
    latency_ms: float
    first_audio_ms: Optional[float] = None
    cached: bool = False


def get_cartesia_api_key(*, refresh_from_env: bool = True) -> str:
    """Resolve CARTESIA_API_KEY from settings / backend/.env without ever logging it."""
    key = (settings.CARTESIA_API_KEY or "").strip()
    if key:
        return key
    if not refresh_from_env:
        return ""
    env_val = (os.getenv("CARTESIA_API_KEY") or "").strip()
    if env_val:
        settings.CARTESIA_API_KEY = env_val
        return env_val
    env_path = BACKEND_ROOT / ".env"
    if env_path.exists():
        try:
            vals = dotenv_values(env_path)
            disk_key = (vals.get("CARTESIA_API_KEY") or "").strip()
            if disk_key:
                settings.CARTESIA_API_KEY = disk_key
                return disk_key
        except Exception:
            pass
    return ""


def _resolve_cartesia_language_code(
    language: str = "Telugu",
    language_code: Optional[str] = None,
) -> str:
    explicit = (language_code or "").strip().lower()
    if explicit:
        return explicit.split("-")[0]
    if (language or "").strip() == "Auto":
        return (settings.CARTESIA_LANGUAGE or "te").strip().lower().split("-")[0] or "te"
    validated = validate_language(language)
    if validated == "Telugu":
        return (settings.CARTESIA_LANGUAGE or "te").strip().lower().split("-")[0] or "te"
    return CARTESIA_LANGUAGE_CODES.get(validated, "te")


def normalize_cartesia_sample_rate(sample_rate: Optional[int]) -> int:
    sr = int(sample_rate or 22050)
    if sr in CARTESIA_SUPPORTED_SAMPLE_RATES:
        return sr
    return min(CARTESIA_SUPPORTED_SAMPLE_RATES, key=lambda candidate: abs(candidate - sr))


def _normalize_sample_rate(sample_rate: Optional[int]) -> int:
    return normalize_cartesia_sample_rate(sample_rate)


def get_cartesia_tts_status() -> Dict[str, Any]:
    """Return non-secret Cartesia readiness metadata."""
    configured = bool(get_cartesia_api_key(refresh_from_env=True))
    return {
        "provider": "cartesia",
        "model": settings.CARTESIA_MODEL,
        "voice_id": settings.CARTESIA_VOICE_ID,
        "language": settings.CARTESIA_LANGUAGE,
        "speed": _normalize_cartesia_speed(),
        "api_version": settings.CARTESIA_API_VERSION,
        "configured": configured,
        "ready": configured,
        "status": "Ready" if configured else "Missing CARTESIA_API_KEY",
        "streaming_supported": True,
        "supported_sample_rates": list(CARTESIA_SUPPORTED_SAMPLE_RATES),
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
    }


def _build_ws_headers(api_key: str) -> Dict[str, str]:
    return {
        "X-API-Key": api_key,
        "Cartesia-Version": settings.CARTESIA_API_VERSION,
    }


async def stream_cartesia_tts_websocket_events(
    text_segments: AsyncIterator[str],
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    sample_rate: int = 22050,
    language_code: Optional[str] = None,
    speed: Optional[float] = None,
    prepare_text: bool = True,
    timeout_seconds: Optional[float] = None,
) -> AsyncIterator[Tuple[str, bytes, Optional[str], str]]:
    """Stream sentence segments over Cartesia WS yielding (event_kind, pcm_bytes, context_id, voice_id)."""
    api_key = get_cartesia_api_key(refresh_from_env=True)
    if not api_key:
        raise CartesiaTtsError("CARTESIA_API_KEY_MISSING", "CARTESIA_API_KEY is not configured.", status_code=503)

    validated = validate_language(language) if (language or "").strip() != "Auto" else "Telugu"
    lang_code = _resolve_cartesia_language_code(validated, language_code=language_code)
    effective_model = (model or settings.CARTESIA_MODEL or "sonic-3.6").strip()
    effective_voice_id = (voice_id or settings.CARTESIA_VOICE_ID).strip()
    effective_speed = _normalize_cartesia_speed(speed)
    sr = _normalize_sample_rate(sample_rate)
    timeout = float(timeout_seconds or settings.CARTESIA_TIMEOUT_SECONDS or 12.0)

    logger.info(
        "CARTESIA_TTS_CALL path=ws_stream model=%s voice=%s lang=%s lang_code=%s speed=%.2f sample_rate=%s",
        effective_model,
        effective_voice_id,
        validated,
        lang_code,
        effective_speed,
        sr,
    )

    out_q: asyncio.Queue[Optional[Tuple[str, Any, Optional[str]]]] = asyncio.Queue(maxsize=128)
    contexts_sent = 0
    contexts_done = 0
    done_sending = False
    base_ctx = f"myshopzzy-{uuid.uuid4().hex[:12]}"

    try:
        async with websockets.connect(
            CARTESIA_WS_URL,
            additional_headers=_build_ws_headers(api_key),
            open_timeout=min(timeout, 8.0),
            close_timeout=2.0,
            max_size=4 * 1024 * 1024,
        ) as ws:
            import json

            async def _reader() -> None:
                try:
                    async for raw_msg in ws:
                        if isinstance(raw_msg, bytes):
                            await out_q.put(("audio", raw_msg, None))
                            continue
                        try:
                            msg = json.loads(raw_msg)
                        except Exception:
                            continue
                        msg_type = (msg.get("type") or "").strip().lower()
                        ctx_id = msg.get("context_id")
                        if msg_type == "chunk" and msg.get("data"):
                            await out_q.put(("audio", base64.b64decode(msg["data"]), ctx_id))
                        elif msg_type == "done" or msg.get("done") is True:
                            await out_q.put(("done", b"", ctx_id))
                        elif msg_type == "error":
                            await out_q.put(("error", msg, ctx_id))
                except websockets.exceptions.ConnectionClosed as cc:
                    close_code = getattr(getattr(cc, "rcvd", None), "code", None)
                    close_reason = getattr(getattr(cc, "rcvd", None), "reason", None)
                    logger.warning(
                        "CARTESIA_WS_CLOSED path=ws_stream code=%s reason=%r",
                        close_code,
                        close_reason,
                    )
                    await out_q.put(("ws_closed", (close_code, close_reason), None))
                except Exception as exc:
                    logger.warning(
                        "CARTESIA_WS_TRANSPORT_ERR path=ws_stream exc=%s detail=%s",
                        exc.__class__.__name__,
                        str(exc)[:240],
                    )
                    await out_q.put(("transport_error", exc, None))
                finally:
                    await out_q.put(None)

            async def _sender() -> None:
                nonlocal contexts_sent, done_sending
                seg_idx = 0
                async for raw_seg in text_segments:
                    text_in = (
                        prepare_for_speech(raw_seg, language=validated)
                        if prepare_text
                        else (raw_seg or "").strip()
                    )
                    if not text_in:
                        continue
                    ctx_id = f"{base_ctx}-{seg_idx}"
                    seg_idx += 1
                    logger.info(
                        "CARTESIA_TTS_TEXT path=ws_stream seg_idx=%d voice=%s model=%s chars=%d text=%r",
                        seg_idx - 1,
                        effective_voice_id,
                        effective_model,
                        len(text_in),
                        text_in,
                    )
                    payload = {
                        "model_id": effective_model,
                        "transcript": text_in[:2500],
                        "voice": {
                            "mode": "id",
                            "id": effective_voice_id,
                        },
                        "language": lang_code,
                        "context_id": ctx_id,
                        "output_format": {
                            "container": "raw",
                            "encoding": "pcm_s16le",
                            "sample_rate": sr,
                        },
                        "generation_config": {
                            "speed": effective_speed,
                        },
                        "continue": False,
                    }
                    contexts_sent += 1
                    await ws.send(json.dumps(payload))
                done_sending = True
                await out_q.put(("sender_done", b"", None))

            recv_task = asyncio.create_task(_reader())
            send_task = asyncio.create_task(_sender())
            stall_timeout = float(getattr(settings, "CARTESIA_STALL_TIMEOUT_SECONDS", 1.5) or 1.5)
            try:
                while True:
                    active_wait_timeout = stall_timeout if contexts_sent > contexts_done else max(timeout, 15.0)
                    item = await asyncio.wait_for(out_q.get(), timeout=active_wait_timeout)
                    if item is None:
                        if contexts_sent > contexts_done:
                            raise CartesiaTtsError(
                                "CARTESIA_WS_CLOSED_EARLY",
                                "Cartesia WebSocket closed before finishing active sentence.",
                                status_code=502,
                            )
                        break
                    kind, payload, ctx_id = item
                    if kind == "audio":
                        yield "audio", payload, ctx_id, effective_voice_id
                    elif kind == "done":
                        contexts_done += 1
                        yield "done", b"", ctx_id, effective_voice_id
                        if done_sending and contexts_done >= contexts_sent:
                            break
                    elif kind == "sender_done":
                        if contexts_sent == 0 or contexts_done >= contexts_sent:
                            break
                    elif kind == "ws_closed":
                        cc_code, cc_reason = payload
                        raise CartesiaTtsError(
                            "CARTESIA_WS_CLOSED",
                            f"Cartesia WebSocket closed mid-stream (code={cc_code}, reason={cc_reason}).",
                            status_code=502,
                        )
                    elif kind == "error":
                        err_msg = payload.get("error") or payload.get("message") or str(payload)
                        err_code = int(payload.get("status_code") or 502)
                        logger.warning(
                            "CARTESIA_WS_ERROR status_code=%s ctx=%s detail=%s",
                            err_code,
                            ctx_id,
                            err_msg[:300],
                        )
                        raise CartesiaTtsError(
                            "CARTESIA_TTS_WS_ERROR",
                            f"Cartesia streaming TTS failed ({err_code}): {err_msg}",
                            status_code=err_code,
                        )
                    elif kind == "transport_error":
                        raise CartesiaTtsError(
                            "CARTESIA_TTS_WS_TRANSPORT_ERROR",
                            f"Cartesia WebSocket stream interrupted: {payload.__class__.__name__}",
                            status_code=502,
                        )
            finally:
                for task in (send_task, recv_task):
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):
                            pass
    except asyncio.TimeoutError as exc:
        logger.warning("CARTESIA_WS_STALL path=ws_stream timeout_s=%.2f", float(getattr(settings, "CARTESIA_STALL_TIMEOUT_SECONDS", 1.5) or 1.5))
        raise CartesiaTtsError("CARTESIA_TTS_STALL", "Cartesia WebSocket TTS stalled for >=1.5s without audio.", status_code=504) from exc
    except CartesiaTtsError:
        raise
    except Exception as exc:
        logger.warning("CARTESIA_TTS_FAILED path=ws_stream exc=%s detail=%s", exc.__class__.__name__, str(exc)[:240])
        raise CartesiaTtsError(
            "CARTESIA_TTS_FAILED",
            f"Cartesia WebSocket TTS failed: {exc.__class__.__name__}",
            status_code=502,
        ) from exc


class CartesiaStreamingSession:
    """Warm per-call Cartesia WebSocket connection with auto-reconnect and 1.5s per-sentence stall guard."""

    def __init__(
        self,
        *,
        voice_id: Optional[str] = None,
        model: Optional[str] = None,
        sample_rate: int = 22050,
        language: str = "Telugu",
        speed: Optional[float] = None,
    ) -> None:
        self.voice_id = (voice_id or settings.CARTESIA_VOICE_ID).strip()
        self.model = (model or settings.CARTESIA_MODEL or "sonic-3.6").strip()
        self.sample_rate = _normalize_sample_rate(sample_rate)
        self.language = language
        self.speed = _normalize_cartesia_speed(speed)
        self._ws: Any = None
        self._lock = asyncio.Lock()
        self._ctx_seq = 0
        self._base_ctx = f"call-{uuid.uuid4().hex[:10]}"

    def update_config(
        self,
        *,
        voice_id: Optional[str] = None,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> None:
        if voice_id:
            self.voice_id = voice_id.strip()
        if sample_rate:
            self.sample_rate = _normalize_sample_rate(sample_rate)
        if language:
            self.language = language
        if speed is not None:
            self.speed = _normalize_cartesia_speed(speed)

    @property
    def is_connected(self) -> bool:
        if self._ws is None:
            return False
        state = getattr(self._ws, "state", None)
        if state is not None and getattr(state, "name", "") != "OPEN":
            return False
        return not bool(getattr(self._ws, "closed", False))

    async def ensure_connected(self) -> Any:
        if self.is_connected:
            return self._ws
        api_key = get_cartesia_api_key(refresh_from_env=True)
        if not api_key:
            raise CartesiaTtsError("CARTESIA_API_KEY_MISSING", "CARTESIA_API_KEY is not configured.", status_code=503)
        await self.close()
        t0 = time.perf_counter()
        try:
            self._ws = await websockets.connect(
                CARTESIA_WS_URL,
                additional_headers=_build_ws_headers(api_key),
                open_timeout=5.0,
                close_timeout=1.5,
                ping_interval=15.0,
                ping_timeout=10.0,
                max_size=4 * 1024 * 1024,
            )
            logger.info(
                "CARTESIA_WS_CONNECTED warm=true connect_ms=%.1f voice=%s sample_rate=%d",
                (time.perf_counter() - t0) * 1000.0,
                self.voice_id,
                self.sample_rate,
            )
            return self._ws
        except Exception as exc:
            self._ws = None
            logger.warning(
                "CARTESIA_WS_CONNECT_FAILED exc=%s detail=%s",
                exc.__class__.__name__,
                str(exc)[:240],
            )
            raise CartesiaTtsError(
                "CARTESIA_WS_CONNECT_FAILED",
                f"Failed to connect Cartesia WebSocket: {exc.__class__.__name__}",
                status_code=502,
            ) from exc

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def stream_sentence_events(
        self,
        sentence_text: str,
        *,
        language: Optional[str] = None,
        voice_id: Optional[str] = None,
        sample_rate: Optional[int] = None,
        speed: Optional[float] = None,
        stall_timeout_seconds: Optional[float] = None,
    ) -> AsyncIterator[Tuple[str, bytes, str, str]]:
        """Stream ONE sentence sequentially on the warm WS; reconnect once if closed cleanly before audio."""
        import json

        clean_text = (sentence_text or "").strip()
        if not clean_text:
            return
        use_lang = language or self.language
        validated = validate_language(use_lang) if (use_lang or "").strip() != "Auto" else "Telugu"
        lang_code = _resolve_cartesia_language_code(validated)
        eff_voice = (voice_id or self.voice_id).strip()
        eff_sr = _normalize_sample_rate(sample_rate or self.sample_rate)
        eff_speed = _normalize_cartesia_speed(speed if speed is not None else self.speed)
        stall_s = float(stall_timeout_seconds or getattr(settings, "CARTESIA_STALL_TIMEOUT_SECONDS", 1.5) or 1.5)

        async with self._lock:
            audio_emitted_for_sentence = False
            for attempt in range(2):
                ws = await self.ensure_connected()
                self._ctx_seq += 1
                ctx_id = f"{self._base_ctx}-s{self._ctx_seq}"
                payload = {
                    "model_id": self.model,
                    "transcript": clean_text[:2500],
                    "voice": {"mode": "id", "id": eff_voice},
                    "language": lang_code,
                    "context_id": ctx_id,
                    "output_format": {
                        "container": "raw",
                        "encoding": "pcm_s16le",
                        "sample_rate": eff_sr,
                    },
                    "generation_config": {"speed": eff_speed},
                    "continue": False,
                }
                logger.info(
                    "CARTESIA_TTS_TEXT path=warm_ws ctx=%s voice=%s model=%s speed=%.2f sr=%d chars=%d text=%r",
                    ctx_id,
                    eff_voice,
                    self.model,
                    eff_speed,
                    eff_sr,
                    len(clean_text),
                    clean_text,
                )
                try:
                    await ws.send(json.dumps(payload))
                    while True:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=stall_s)
                        if isinstance(raw_msg, bytes):
                            audio_emitted_for_sentence = True
                            yield "audio", raw_msg, ctx_id, eff_voice
                            continue
                        try:
                            msg = json.loads(raw_msg)
                        except Exception:
                            continue
                        msg_type = (msg.get("type") or "").strip().lower()
                        msg_ctx = msg.get("context_id")
                        if msg_ctx and msg_ctx != ctx_id:
                            continue
                        if msg_type == "chunk" and msg.get("data"):
                            audio_emitted_for_sentence = True
                            yield "audio", base64.b64decode(msg["data"]), ctx_id, eff_voice
                        elif msg_type == "done" or msg.get("done") is True:
                            yield "done", b"", ctx_id, eff_voice
                            return
                        elif msg_type == "error":
                            err_code = int(msg.get("status_code") or 502)
                            err_msg = str(msg.get("error") or msg.get("message") or msg)[:300]
                            logger.warning(
                                "CARTESIA_WS_ERROR ctx=%s status_code=%s detail=%s",
                                ctx_id,
                                err_code,
                                err_msg,
                            )
                            await self.close()
                            raise CartesiaTtsError(
                                "CARTESIA_TTS_WS_ERROR",
                                f"Cartesia WS error ({err_code}): {err_msg}",
                                status_code=err_code,
                            )
                except asyncio.TimeoutError as exc:
                    logger.warning(
                        "CARTESIA_WS_STALL ctx=%s stall_s=%.2f partial_emitted=%s",
                        ctx_id,
                        stall_s,
                        audio_emitted_for_sentence,
                    )
                    await self.close()
                    raise CartesiaTtsError(
                        "CARTESIA_TTS_STALL",
                        f"Cartesia produced no audio for {stall_s:.1f}s.",
                        status_code=504,
                    ) from exc
                except websockets.exceptions.ConnectionClosed as cc:
                    close_code = getattr(getattr(cc, "rcvd", None), "code", None)
                    close_reason = getattr(getattr(cc, "rcvd", None), "reason", None)
                    logger.warning(
                        "CARTESIA_WS_CLOSED ctx=%s code=%s reason=%r attempt=%d partial_emitted=%s",
                        ctx_id,
                        close_code,
                        close_reason,
                        attempt,
                        audio_emitted_for_sentence,
                    )
                    await self.close()
                    if attempt == 0 and not audio_emitted_for_sentence:
                        logger.info("CARTESIA_WS_RECONNECTING ctx=%s reason=closed_before_audio", ctx_id)
                        continue
                    raise CartesiaTtsError(
                        "CARTESIA_WS_CLOSED",
                        f"Cartesia WS closed (code={close_code}, reason={close_reason}).",
                        status_code=502,
                    ) from cc
                except CartesiaTtsError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "CARTESIA_WS_STREAM_ERR ctx=%s exc=%s detail=%s",
                        ctx_id,
                        exc.__class__.__name__,
                        str(exc)[:240],
                    )
                    await self.close()
                    if attempt == 0 and not audio_emitted_for_sentence:
                        continue
                    raise CartesiaTtsError(
                        "CARTESIA_TTS_FAILED",
                        f"Cartesia warm WS failed: {exc.__class__.__name__}",
                        status_code=502,
                    ) from exc


async def stream_cartesia_tts_websocket(
    text_segments: AsyncIterator[str],
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    sample_rate: int = 22050,
    language_code: Optional[str] = None,
    speed: Optional[float] = None,
    prepare_text: bool = True,
    timeout_seconds: Optional[float] = None,
) -> AsyncIterator[Tuple[bytes, str, str]]:
    """Stream sentence segments over a single Cartesia WebSocket session and yield raw PCM16 chunks."""
    async for kind, pcm_bytes, _ctx_id, voice_out in stream_cartesia_tts_websocket_events(
        text_segments,
        language=language,
        voice_id=voice_id,
        model=model,
        sample_rate=sample_rate,
        language_code=language_code,
        speed=speed,
        prepare_text=prepare_text,
        timeout_seconds=timeout_seconds,
    ):
        if kind == "audio" and pcm_bytes:
            yield pcm_bytes, "audio/pcm", voice_out


async def synthesize_cartesia_rest_tts(
    text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    output_format: str = "wav",
    sample_rate: int = 22050,
    language_code: Optional[str] = None,
    speed: Optional[float] = None,
    prepare_text: bool = True,
    timeout_seconds: Optional[float] = None,
) -> CartesiaTtsResult:
    """Synthesize a single clip over Cartesia REST `POST /tts/bytes` passing `generation_config.speed`."""
    api_key = get_cartesia_api_key(refresh_from_env=True)
    if not api_key:
        raise CartesiaTtsError("CARTESIA_API_KEY_MISSING", "CARTESIA_API_KEY is not configured.", status_code=503)

    validated = validate_language(language) if (language or "").strip() != "Auto" else "Telugu"
    clean_text = (
        prepare_for_speech(text, language=validated)
        if prepare_text
        else (text or "").strip()
    )
    if not clean_text:
        raise CartesiaTtsError("EMPTY_TTS_TEXT", "Cannot synthesize empty text.", status_code=400)

    effective_model = (model or settings.CARTESIA_MODEL or "sonic-3.6").strip()
    effective_voice_id = (voice_id or settings.CARTESIA_VOICE_ID).strip()
    effective_speed = _normalize_cartesia_speed(speed)
    sr = _normalize_sample_rate(sample_rate)
    lang_code = _resolve_cartesia_language_code(validated, language_code=language_code)
    timeout = float(timeout_seconds or settings.CARTESIA_TIMEOUT_SECONDS or 12.0)

    logger.info(
        "CARTESIA_TTS_CALL path=rest model=%s voice=%s lang=%s lang_code=%s speed=%.2f sample_rate=%s",
        effective_model,
        effective_voice_id,
        validated,
        lang_code,
        effective_speed,
        sr,
    )

    t0 = time.perf_counter()
    body = {
        "model_id": effective_model,
        "transcript": clean_text[:2500],
        "voice": {"mode": "id", "id": effective_voice_id},
        "language": lang_code,
        "output_format": {
            "container": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": sr,
        },
        "generation_config": {
            "speed": effective_speed,
        },
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            f"{CARTESIA_REST_BASE_URL}/tts/bytes",
            headers={**_build_ws_headers(api_key), "Content-Type": "application/json"},
            json=body,
        )
        if resp.status_code >= 400:
            raise CartesiaTtsError(
                "CARTESIA_TTS_REST_ERROR",
                f"Cartesia REST TTS failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        pcm = resp.content

    if not pcm:
        raise CartesiaTtsError("CARTESIA_EMPTY_AUDIO", "Cartesia REST TTS returned no audio bytes.", status_code=502)

    trimmed_pcm = trim_pcm_silence(
        pcm,
        sample_rate=sr,
        max_head_ms=35,
        max_tail_ms=45,
        sentence_end=clean_text.endswith((".", "!", "?", "।")),
    ) or pcm
    wav_bytes = pcm_to_wav_bytes(trimmed_pcm, sample_rate=sr)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return CartesiaTtsResult(
        audio_bytes=trimmed_pcm if output_format == "pcm" else wav_bytes,
        media_type="audio/pcm" if output_format == "pcm" else "audio/wav",
        provider="cartesia",
        model=effective_model,
        voice_id=effective_voice_id,
        sample_rate=sr,
        latency_ms=total_ms,
        first_audio_ms=total_ms,
        cached=False,
    )


async def synthesize_cartesia_tts(
    text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    output_format: str = "wav",
    sample_rate: int = 22050,
    language_code: Optional[str] = None,
    speed: Optional[float] = None,
    prepare_text: bool = True,
    use_cache: bool = True,
    timeout_seconds: Optional[float] = None,
) -> CartesiaTtsResult:
    """Synthesize a single clip over Cartesia WS with disk caching keyed by provider+model+voice+speed."""
    validated = validate_language(language) if (language or "").strip() != "Auto" else "Telugu"
    clean_text = (
        prepare_for_speech(text, language=validated)
        if prepare_text
        else (text or "").strip()
    )
    if not clean_text:
        raise CartesiaTtsError("EMPTY_TTS_TEXT", "Cannot synthesize empty text.", status_code=400)

    effective_model = (model or settings.CARTESIA_MODEL or "sonic-3.6").strip()
    effective_voice_id = (voice_id or settings.CARTESIA_VOICE_ID).strip()
    effective_speed = _normalize_cartesia_speed(speed)
    sr = _normalize_sample_rate(sample_rate)
    lang_code = _resolve_cartesia_language_code(validated, language_code=language_code)

    mem_key = ("cartesia", effective_model, effective_voice_id, sr, lang_code, effective_speed, clean_text)
    disk_path = build_tts_disk_cache_path(
        provider="cartesia",
        model=effective_model,
        voice_id=effective_voice_id,
        clean_text=clean_text,
        validated=f"{validated}:{lang_code}",
        sample_rate=sr,
        pace=effective_speed,
        temperature=0.0,
        pitch=0.0,
    )
    allow_disk_cache = use_cache and (os.getenv("PYTEST_CURRENT_TEST") is None)

    if use_cache:
        mem_wav = _MEMORY_CACHE.get(mem_key)
        if mem_wav:
            audio_out = mem_wav[44:] if output_format == "pcm" and mem_wav[:4] == b"RIFF" else mem_wav
            return CartesiaTtsResult(
                audio_bytes=audio_out,
                media_type="audio/pcm" if output_format == "pcm" else "audio/wav",
                provider="cartesia",
                model=effective_model,
                voice_id=effective_voice_id,
                sample_rate=sr,
                latency_ms=0.5,
                first_audio_ms=0.5,
                cached=True,
            )
    if allow_disk_cache and disk_path.exists():
        try:
            disk_wav = disk_path.read_bytes()
            if len(disk_wav) > 44 and disk_wav[:4] == b"RIFF":
                if len(_MEMORY_CACHE) > 200:
                    _MEMORY_CACHE.clear()
                _MEMORY_CACHE[mem_key] = disk_wav
                audio_out = disk_wav[44:] if output_format == "pcm" else disk_wav
                return CartesiaTtsResult(
                    audio_bytes=audio_out,
                    media_type="audio/pcm" if output_format == "pcm" else "audio/wav",
                    provider="cartesia",
                    model=effective_model,
                    voice_id=effective_voice_id,
                    sample_rate=sr,
                    latency_ms=1.0,
                    first_audio_ms=1.0,
                    cached=True,
                )
        except Exception:
            pass

    t0 = time.perf_counter()
    first_chunk_ms: Optional[float] = None
    pcm_parts: List[bytes] = []

    async def _one_seg() -> AsyncIterator[str]:
        yield clean_text

    async for chunk_bytes, _mt, _v in stream_cartesia_tts_websocket(
        _one_seg(),
        language=validated,
        voice_id=effective_voice_id,
        model=effective_model,
        sample_rate=sr,
        language_code=lang_code,
        speed=effective_speed,
        prepare_text=False,
        timeout_seconds=timeout_seconds,
    ):
        if chunk_bytes:
            if first_chunk_ms is None:
                first_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            pcm_parts.append(chunk_bytes)

    pcm = b"".join(pcm_parts)
    if not pcm:
        raise CartesiaTtsError("CARTESIA_EMPTY_AUDIO", "Cartesia returned no audio bytes.", status_code=502)

    trimmed_pcm = trim_pcm_silence(
        pcm,
        sample_rate=sr,
        max_head_ms=35,
        max_tail_ms=45,
        sentence_end=clean_text.endswith((".", "!", "?", "।")),
    ) or pcm
    wav_bytes = pcm_to_wav_bytes(trimmed_pcm, sample_rate=sr)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if use_cache:
        if len(_MEMORY_CACHE) > 200:
            _MEMORY_CACHE.clear()
        _MEMORY_CACHE[mem_key] = wav_bytes
    if allow_disk_cache:
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = disk_path.with_suffix(".wav.tmp")
            tmp_p.write_bytes(wav_bytes)
            tmp_p.replace(disk_path)
        except Exception:
            pass

    return CartesiaTtsResult(
        audio_bytes=trimmed_pcm if output_format == "pcm" else wav_bytes,
        media_type="audio/pcm" if output_format == "pcm" else "audio/wav",
        provider="cartesia",
        model=effective_model,
        voice_id=effective_voice_id,
        sample_rate=sr,
        latency_ms=total_ms,
        first_audio_ms=first_chunk_ms or total_ms,
        cached=False,
    )


def get_cached_cartesia_wav(
    text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    sample_rate: int = 22050,
    language_code: Optional[str] = None,
    speed: Optional[float] = None,
    prepare_text: bool = False,
) -> Optional[Tuple[bytes, str, str]]:
    """Synchronously return cached WAV bytes (memory or disk) for Cartesia if already pre-generated."""
    validated = validate_language(language) if (language or "").strip() != "Auto" else "Telugu"
    clean_text = (
        prepare_for_speech(text, language=validated)
        if prepare_text
        else (text or "").strip()
    )
    if not clean_text:
        return None
    effective_model = (model or settings.CARTESIA_MODEL or "sonic-3.6").strip()
    effective_voice_id = (voice_id or settings.CARTESIA_VOICE_ID).strip()
    effective_speed = _normalize_cartesia_speed(speed)
    sr = _normalize_sample_rate(sample_rate)
    lang_code = _resolve_cartesia_language_code(validated, language_code=language_code)

    mem_key = ("cartesia", effective_model, effective_voice_id, sr, lang_code, effective_speed, clean_text)
    mem_wav = _MEMORY_CACHE.get(mem_key)
    if mem_wav:
        return mem_wav, effective_model, effective_voice_id

    if os.getenv("PYTEST_CURRENT_TEST") is None:
        disk_path = build_tts_disk_cache_path(
            provider="cartesia",
            model=effective_model,
            voice_id=effective_voice_id,
            clean_text=clean_text,
            validated=f"{validated}:{lang_code}",
            sample_rate=sr,
            pace=effective_speed,
            temperature=0.0,
            pitch=0.0,
        )
        if disk_path.exists():
            try:
                disk_wav = disk_path.read_bytes()
                if len(disk_wav) > 44 and disk_wav[:4] == b"RIFF":
                    if len(_MEMORY_CACHE) > 200:
                        _MEMORY_CACHE.clear()
                    _MEMORY_CACHE[mem_key] = disk_wav
                    return disk_wav, effective_model, effective_voice_id
            except Exception:
                pass
    return None


def collect_prewarm_clips_for_voice() -> List[Tuple[str, str]]:
    """Return deduplicated (text, language) pairs covering greeting, pitch variants, plan diff, fillers, hold, outage."""
    from app.services.sarvam_tts_service import (
        get_backchannel_pool_texts,
        get_filler_pool_texts,
        get_reaction_pool_texts,
    )
    from app.services.voice_orchestrator import (
        NO_WEBSITE_PITCH_VARIANTS_TE,
        build_initial_greeting,
    )

    plan_diff_clips = [
        (
            "Pro లోనే online store, shop billing, delivery ఇంకా coupons అన్నీ వస్తాయి sir. Advance లో extra గా వేరే దేశాల నుంచి orders, offer notifications ఉంటాయి, India లో sell చేస్తే Pro సరిపోతుంది.",
            "Telugu",
        ),
        (
            "Pro లోనే online store, shop billing, delivery ఇంకా coupons అన్నీ వస్తాయి madam. Advance లో extra గా వేరే దేశాల నుంచి orders, offer notifications ఉంటాయి, India లో sell చేస్తే Pro సరిపోతుంది.",
            "Telugu",
        ),
        (
            "Simple గా చెప్పాలంటే sir, India లో sell చేస్తే Pro చాలు. వేరే దేశాలకి కూడా అమ్మాలంటే Advance.",
            "Telugu",
        ),
        (
            "Simple గా చెప్పాలంటే madam, India లో sell చేస్తే Pro చాలు. వేరే దేశాలకి కూడా అమ్మాలంటే Advance.",
            "Telugu",
        ),
        (
            "Sir, Pro covers online store, shop billing, delivery, and coupons. Advance adds international orders and offer notifications, so Pro is enough in India, sir.",
            "English",
        ),
        (
            "To keep it simple, sir, Pro is enough if you sell in India. Advance adds international orders.",
            "English",
        ),
    ]

    raw_list: List[Tuple[str, str]] = [
        (build_initial_greeting(language="Telugu", call_direction="inbound"), "Telugu"),
        (build_initial_greeting(language="Telugu", call_direction="inbound", honorific="madam"), "Telugu"),
        (build_initial_greeting(language="English", call_direction="inbound"), "English"),
        *((variant_text, "Telugu") for variant_text in NO_WEBSITE_PITCH_VARIANTS_TE),
        *plan_diff_clips,
        ("ఒక్క నిమిషం sir…", "Telugu"),
        ("ఒక్క నిమిషం madam…", "Telugu"),
        ("ఒక్క నిమిషం అండి…", "Telugu"),
        ("One moment sir…", "English"),
        ("One moment madam…", "English"),
        ("Sorry sir, ఒకసారి మళ్ళీ చెప్తారా?", "Telugu"),
        ("Sorry madam, ఒకసారి మళ్ళీ చెప్తారా?", "Telugu"),
        ("Sorry అండి, ఒకసారి మళ్ళీ చెప్తారా?", "Telugu"),
        ("Sorry sir, could you please repeat that once?", "English"),
        ("Sorry sir, network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా.", "Telugu"),
        ("Sorry madam, network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా.", "Telugu"),
        ("Sorry అండి, network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా.", "Telugu"),
        ("Sorry sir, the network is a bit slow right now. I will call you back in a minute.", "English"),
        *[(txt, "Telugu") for txt in get_filler_pool_texts(language="Telugu", honorific="sir")],
        *[(txt, "Telugu") for txt in get_filler_pool_texts(language="Telugu", honorific="madam")],
        *[(txt, "Telugu") for txt in get_reaction_pool_texts(language="Telugu", honorific="sir")],
        *[(txt, "Telugu") for txt in get_reaction_pool_texts(language="Telugu", honorific="madam")],
        *[(txt, "Telugu") for txt in get_backchannel_pool_texts(language="Telugu")],
        *[(txt, "English") for txt in get_filler_pool_texts(language="English", honorific="sir")],
        *[(txt, "English") for txt in get_filler_pool_texts(language="English", honorific="madam")],
        *[(txt, "English") for txt in get_reaction_pool_texts(language="English", honorific="sir")],
        *[(txt, "English") for txt in get_backchannel_pool_texts(language="English")],
        ("Yes, sir.", "English"),
        ("Right, sir.", "English"),
        ("Got it, sir.", "English"),
    ]
    seen = set()
    deduped: List[Tuple[str, str]] = []
    for txt, lang in raw_list:
        clean = (txt or "").strip()
        if clean and (clean, lang) not in seen:
            seen.add((clean, lang))
            deduped.append((clean, lang))
    return deduped


async def pregenerate_cartesia_voice_cache(
    *,
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    speed: Optional[float] = None,
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    """Ensure all standard call clips for a Cartesia voice are synthesized & saved to disk cache."""
    from app.services.call_orchestrator import normalize_text_for_telephone_speech

    target_voice = (voice_id or settings.CARTESIA_VOICE_ID).strip()
    target_model = (model or settings.CARTESIA_MODEL or "sonic-3.6").strip()
    effective_speed = _normalize_cartesia_speed(speed)
    clips = collect_prewarm_clips_for_voice()
    sem = asyncio.Semaphore(1)
    chars_synthesized = 0
    chars_total_clips = 0
    synthesized_count = 0
    cache_hit_count = 0
    errors: List[str] = []

    async def _one(raw_text: str, lang: str) -> None:
        nonlocal chars_synthesized, chars_total_clips, synthesized_count, cache_hit_count
        spoken = normalize_text_for_telephone_speech(raw_text, language=lang) or raw_text
        chars_total_clips += len(spoken)
        async with sem:
            try:
                if force_regenerate:
                    res = await synthesize_cartesia_tts(
                        spoken,
                        language=lang,
                        voice_id=target_voice,
                        model=target_model,
                        output_format="wav",
                        sample_rate=22050,
                        speed=effective_speed,
                        prepare_text=False,
                        use_cache=False,
                    )
                    # Force write to disk & memory explicitly when force_regenerate=True
                    validated = validate_language(lang)
                    lang_code = _resolve_cartesia_language_code(validated)
                    disk_path = build_tts_disk_cache_path(
                        provider="cartesia",
                        model=target_model,
                        voice_id=target_voice,
                        clean_text=spoken,
                        validated=f"{validated}:{lang_code}",
                        sample_rate=22050,
                        pace=effective_speed,
                        temperature=0.0,
                        pitch=0.0,
                    )
                    disk_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = disk_path.with_suffix(".wav.tmp")
                    tmp_p.write_bytes(res.audio_bytes)
                    tmp_p.replace(disk_path)
                    _MEMORY_CACHE[("cartesia", target_model, target_voice, 22050, lang_code, effective_speed, spoken)] = res.audio_bytes
                    chars_synthesized += len(spoken)
                    synthesized_count += 1
                else:
                    res = await synthesize_cartesia_tts(
                        spoken,
                        language=lang,
                        voice_id=target_voice,
                        model=target_model,
                        output_format="wav",
                        sample_rate=22050,
                        speed=effective_speed,
                        prepare_text=False,
                        use_cache=True,
                    )
                    if res.cached:
                        cache_hit_count += 1
                    else:
                        chars_synthesized += len(spoken)
                        synthesized_count += 1
            except Exception as exc:
                errors.append(f"{lang}:{spoken[:35]} -> {exc}")

    await asyncio.gather(*(_one(t, l) for t, l in clips))
    return {
        "voice_id": target_voice,
        "model": target_model,
        "total_clips": len(clips),
        "synthesized_count": synthesized_count,
        "cache_hit_count": cache_hit_count,
        "chars_synthesized": chars_synthesized,
        "chars_total_clips": chars_total_clips,
        "errors": errors,
    }


async def list_cartesia_voices(
    *,
    query: Optional[str] = None,
    limit: int = 100,
    gender: Optional[str] = None,
    language: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query Cartesia's REST `/voices` endpoint and optionally filter voices."""
    api_key = get_cartesia_api_key(refresh_from_env=True)
    if not api_key:
        raise CartesiaTtsError("CARTESIA_API_KEY_MISSING", "CARTESIA_API_KEY is not configured.", status_code=503)

    headers = _build_ws_headers(api_key)
    params: Dict[str, Any] = {"limit": max(1, min(int(limit), 200))}
    if query:
        params["q"] = query
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(f"{CARTESIA_REST_BASE_URL}/voices", headers=headers, params=params)
        if resp.status_code >= 400:
            raise CartesiaTtsError(
                "CARTESIA_LIST_VOICES_FAILED",
                f"Failed to list Cartesia voices ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        payload = resp.json()

    items = payload if isinstance(payload, list) else (payload.get("data") or payload.get("voices") or [])
    filtered: List[Dict[str, Any]] = []
    q_low = (query or "").strip().lower()
    g_low = (gender or "").strip().lower()
    l_low = (language or "").strip().lower()

    for v in items:
        if not isinstance(v, dict):
            continue
        if g_low and (str(v.get("gender") or "").strip().lower() != g_low):
            continue
        v_lang = str(v.get("language") or "").strip().lower()
        if l_low and v_lang and v_lang != l_low:
            continue
        if q_low:
            hay = " ".join(
                [
                    str(v.get("name") or ""),
                    str(v.get("description") or ""),
                    str(v.get("language") or ""),
                    str(v.get("tagline") or ""),
                ]
            ).lower()
            if q_low not in hay and params.get("q") is None:
                continue
        filtered.append(v)
    return filtered


async def list_cartesia_accents(*, language: Optional[str] = None, is_localizable: bool = True) -> List[Dict[str, Any]]:
    """Fetch Cartesia's available voice accents from `/accents`."""
    api_key = get_cartesia_api_key(refresh_from_env=True)
    if not api_key:
        raise CartesiaTtsError("CARTESIA_API_KEY_MISSING", "CARTESIA_API_KEY is not configured.", status_code=503)

    params: Dict[str, Any] = {"is_localizable": str(bool(is_localizable)).lower()}
    if language:
        params["language"] = language
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{CARTESIA_REST_BASE_URL}/accents",
            headers=_build_ws_headers(api_key),
            params=params,
        )
        if resp.status_code >= 400:
            raise CartesiaTtsError(
                "CARTESIA_LIST_ACCENTS_FAILED",
                f"Failed to list Cartesia accents ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        data = resp.json()
    return data if isinstance(data, list) else (data.get("data") or data.get("accents") or [])


async def localize_cartesia_voice(
    *,
    voice_id: str,
    name: str,
    accent: str,
    description: str = "",
    original_speaker_gender: str = "female",
    language: Optional[str] = None,
    access: str = "private",
) -> Dict[str, Any]:
    """Call Cartesia `POST /voices/localize` to adapt an existing voice to another accent/language."""
    api_key = get_cartesia_api_key(refresh_from_env=True)
    if not api_key:
        raise CartesiaTtsError("CARTESIA_API_KEY_MISSING", "CARTESIA_API_KEY is not configured.", status_code=503)

    body: Dict[str, Any] = {
        "voice_id": voice_id,
        "name": name,
        "accent": accent,
        "original_speaker_gender": original_speaker_gender,
        "access": access,
    }
    if language:
        body["language"] = language
    if description:
        body["description"] = description

    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            f"{CARTESIA_REST_BASE_URL}/voices/localize",
            headers={**_build_ws_headers(api_key), "Content-Type": "application/json"},
            json=body,
        )
        if resp.status_code >= 400:
            raise CartesiaTtsError(
                "CARTESIA_LOCALIZE_FAILED",
                f"Cartesia voice localization failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        return resp.json()
