"""Sarvam Instant Voice Cloning service (create_voice, convert, convert_stream, and WS streaming)."""

import asyncio
import base64
from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from sarvamai import AsyncSarvamAI

from app.core.config import settings
from app.services.voice_orchestrator import SUPPORTED_LANGUAGES, VoiceOrchestratorError, validate_language

_CLONING_CLIENTS: Dict[Tuple[int, str, int, float], AsyncSarvamAI] = {}


def _get_voice_cloning_client(api_key: str, timeout: float) -> AsyncSarvamAI:
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    key = (loop_id, api_key, id(AsyncSarvamAI), float(timeout))
    client = _CLONING_CLIENTS.get(key)
    if client is not None:
        return client
    client = AsyncSarvamAI(api_subscription_key=api_key, timeout=timeout)
    if len(_CLONING_CLIENTS) > 8:
        _CLONING_CLIENTS.clear()
    _CLONING_CLIENTS[key] = client
    return client

VOICE_CLONING_LANGUAGE_CODES: Dict[str, str] = {
    "English": "en-IN",
    "Telugu": "te-IN",
    "Hindi": "hi-IN",
}
_BCP47_TO_LANGUAGE: Dict[str, str] = {v.lower(): k for k, v in VOICE_CLONING_LANGUAGE_CODES.items()}

ALLOWED_CLONE_AUDIO_EXTENSIONS = {".wav", ".mp3"}
ALLOWED_CLONE_AUDIO_MIME_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    "audio/mpeg",
    "audio/mp3",
}
ALLOWED_CLONE_STYLES = {"conversational", "audiobooks", "entertainment", "sales"}
ALLOWED_CLONE_GENDERS = {"male", "female"}
MAX_CLONE_AUDIO_BYTES = 50 * 1024 * 1024  # Sarvam POST /voices/create 50 MB limit
MAX_CLONE_CONVERT_CHARS = 1000  # Sarvam voice_cloning.convert 1000-char limit
DEFAULT_CLONE_SPEECH_PACE = 1.2


def resolve_cloning_pace(pace: Optional[float] = None) -> float:
    """Resolve and clamp conversational TTS pace while preserving pitch and voice timbre."""
    raw = float(getattr(settings, "SARVAM_TTS_PACE", DEFAULT_CLONE_SPEECH_PACE) if pace is None else pace)
    return round(max(0.7, min(1.6, raw)), 2)

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?:[.!?।॥]+|\n+)(?=\s|$)")


@dataclass
class ClonedVoiceCreationResult:
    """Result returned by Sarvam POST /voices/create."""

    voice_id: str
    voice_name: str
    status: str
    reference_language: str
    language_code: str
    reference_text: Optional[str]
    background_noise_removed: Optional[bool]
    latency_ms: float


@dataclass
class ClonedSpeechResult:
    """Synthesized speech audio payload from Sarvam voice_cloning.convert."""

    audio_bytes: bytes
    media_type: str
    provider: str
    voice_id: str
    language_code: str
    sample_rate: int
    audio_duration: Optional[float]
    request_id: Optional[str]
    latency_ms: float


class VoiceCloningError(Exception):
    """Structured domain error for Sarvam Instant Voice Cloning operations."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


def _require_sarvam_key() -> str:
    api_key = (settings.SARVAM_API_KEY or "").strip()
    if not api_key:
        raise VoiceCloningError(
            "SARVAM_API_KEY_MISSING",
            "SARVAM_API_KEY is not configured in backend/.env.",
            status_code=503,
        )
    return api_key


def resolve_cloning_language_code(language: str) -> Tuple[str, str]:
    """Resolve English/Telugu/Hindi or BCP-47 code to (canonical_language, en-IN/te-IN/hi-IN)."""
    raw = (language or "English").strip()
    if raw.lower() in _BCP47_TO_LANGUAGE:
        canonical = _BCP47_TO_LANGUAGE[raw.lower()]
        return canonical, VOICE_CLONING_LANGUAGE_CODES[canonical]
    try:
        canonical = validate_language(raw, allow_auto=False)
    except VoiceOrchestratorError as exc:
        raise VoiceCloningError(exc.code, exc.message, status_code=400) from exc
    return canonical, VOICE_CLONING_LANGUAGE_CODES[canonical]


def _sniff_wav_or_mp3(audio_bytes: bytes) -> Optional[Tuple[str, str]]:
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return ".wav", "audio/wav"
    if audio_bytes.startswith(b"ID3"):
        return ".mp3", "audio/mpeg"
    if len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0:
        return ".mp3", "audio/mpeg"
    return None


def validate_reference_audio(
    audio_bytes: bytes,
    *,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
) -> Tuple[str, str]:
    """Validate WAV/MP3 format and 50 MB size cap for Sarvam voice cloning."""
    if not audio_bytes:
        raise VoiceCloningError("EMPTY_AUDIO", "Reference voice recording cannot be empty.")
    if len(audio_bytes) > MAX_CLONE_AUDIO_BYTES:
        raise VoiceCloningError(
            "AUDIO_TOO_LARGE",
            "Reference audio exceeds Sarvam's 50 MB maximum upload limit.",
            status_code=413,
        )

    ext = Path(filename or "").suffix.lower()
    mime = (content_type or "").split(";")[0].strip().lower()
    sniffed = _sniff_wav_or_mp3(audio_bytes)

    if ext and ext not in ALLOWED_CLONE_AUDIO_EXTENSIONS:
        raise VoiceCloningError(
            "UNSUPPORTED_AUDIO_FORMAT",
            f"Unsupported audio file '{ext}'. Upload a WAV or MP3 recording.",
        )
    if mime and mime not in ALLOWED_CLONE_AUDIO_MIME_TYPES:
        raise VoiceCloningError(
            "UNSUPPORTED_AUDIO_FORMAT",
            f"Unsupported audio MIME type '{mime}'. Upload a WAV or MP3 recording.",
        )

    if sniffed is not None:
        resolved_ext, resolved_mime = sniffed
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename or "voice_sample").stem).strip("_") or "voice_sample"
        return f"{safe_stem}{resolved_ext}", resolved_mime

    if ext in ALLOWED_CLONE_AUDIO_EXTENSIONS:
        resolved_mime = "audio/wav" if ext == ".wav" else "audio/mpeg"
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename or "voice_sample").stem).strip("_") or "voice_sample"
        return f"{safe_stem}{ext}", resolved_mime

    if mime in ALLOWED_CLONE_AUDIO_MIME_TYPES:
        is_wav = "wav" in mime
        return ("voice_sample.wav", "audio/wav") if is_wav else ("voice_sample.mp3", "audio/mpeg")

    raise VoiceCloningError(
        "UNSUPPORTED_AUDIO_FORMAT",
        "Could not verify WAV or MP3 recording format. Please upload a valid .wav or .mp3 file.",
    )


def split_clone_tts_text(text: str, max_chars: int = MAX_CLONE_CONVERT_CHARS) -> List[str]:
    """Split text cleanly into chunks <= max_chars without cutting words mid-token."""
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    parts: List[str] = []
    remaining = clean
    while len(remaining) > max_chars:
        cut = -1
        for m in _SENTENCE_SPLIT_RE.finditer(remaining[: max_chars + 1]):
            if m.end() <= max_chars:
                cut = m.end()
        if cut <= 0:
            cut = remaining.rfind(" ", 1, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        chunk = remaining[:cut].strip()
        if chunk:
            parts.append(chunk)
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _map_sarvam_cloning_exception(exc: Exception, operation: str) -> VoiceCloningError:
    if isinstance(exc, VoiceCloningError):
        return exc
    err_str = str(exc)
    lower = err_str.lower()
    if "tier_limit_reached" in lower:
        return VoiceCloningError(
            "VOICE_CLONE_TIER_LIMIT",
            "Sarvam voice library quota reached for this account tier.",
            status_code=403,
        )
    if any(tok in lower for tok in ("401", "unauthorized", "invalid api key", "api key")):
        return VoiceCloningError(
            "INVALID_SARVAM_API_KEY",
            "Sarvam API key was rejected during voice cloning.",
            status_code=503,
        )
    if "403" in lower or "forbidden" in lower:
        return VoiceCloningError(
            "SARVAM_VOICE_CLONING_FORBIDDEN",
            "Sarvam voice cloning permission denied for the configured key.",
            status_code=403,
        )
    if isinstance(exc, asyncio.TimeoutError) or "timeout" in lower:
        return VoiceCloningError(
            "SARVAM_VOICE_CLONING_TIMEOUT",
            f"Sarvam voice cloning {operation} timed out.",
            status_code=504,
        )
    return VoiceCloningError(
        "SARVAM_VOICE_CLONING_FAILED",
        f"Sarvam voice cloning {operation} failed ({exc.__class__.__name__}).",
        status_code=502,
    )


def get_voice_cloning_status() -> Dict[str, Any]:
    """Return Sarvam Instant Voice Cloning readiness without exposing API credentials."""
    configured = bool((settings.SARVAM_API_KEY or "").strip())
    return {
        "provider": "sarvam_voice_cloning",
        "configured": configured,
        "ready": configured,
        "status": "Ready" if configured else "Missing SARVAM_API_KEY",
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
        "supported_language_codes": dict(VOICE_CLONING_LANGUAGE_CODES),
        "accepted_formats": ["wav", "mp3"],
        "max_audio_bytes": MAX_CLONE_AUDIO_BYTES,
        "max_text_chars": MAX_CLONE_CONVERT_CHARS,
    }


async def create_cloned_voice(
    audio_bytes: bytes,
    *,
    voice_name: str,
    language: str = "English",
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
    style: Optional[str] = "conversational",
    gender: Optional[str] = None,
    remove_background_noise: bool = True,
) -> ClonedVoiceCreationResult:
    """Create a persistent Sarvam cloned voice via POST /voices/create and return voice_id."""
    clean_name = (voice_name or "").strip()
    if not clean_name or len(clean_name) > 100:
        raise VoiceCloningError(
            "INVALID_VOICE_NAME",
            "Voice name must be between 1 and 100 characters.",
        )

    canonical_lang, lang_code = resolve_cloning_language_code(language)
    safe_filename, resolved_mime = validate_reference_audio(
        audio_bytes,
        filename=filename,
        content_type=content_type,
    )

    clean_style = (style or "").strip().lower() or None
    if clean_style and clean_style not in ALLOWED_CLONE_STYLES:
        raise VoiceCloningError(
            "INVALID_CLONE_STYLE",
            f"Unsupported style '{style}'. Allowed: {sorted(ALLOWED_CLONE_STYLES)}.",
        )

    clean_gender = (gender or "").strip().lower() or None
    if clean_gender and clean_gender not in ALLOWED_CLONE_GENDERS:
        raise VoiceCloningError(
            "INVALID_CLONE_GENDER",
            f"Unsupported gender '{gender}'. Allowed: {sorted(ALLOWED_CLONE_GENDERS)}.",
        )

    api_key = _require_sarvam_key()
    t0 = time.perf_counter()

    client = _get_voice_cloning_client(
        api_key,
        max(settings.SARVAM_TIMEOUT_SECONDS, 45.0),
    )
    kwargs: Dict[str, Any] = {
        "file": (safe_filename, audio_bytes, resolved_mime),
        "name": clean_name,
        "language": lang_code,
        "remove_background_noise": remove_background_noise,
    }
    if clean_style:
        kwargs["style"] = clean_style
    if clean_gender:
        kwargs["gender"] = clean_gender

    try:
        response = await asyncio.wait_for(
            client.voice_cloning.create_voice(**kwargs),
            timeout=max(settings.SARVAM_TIMEOUT_SECONDS, 45.0),
        )
    except Exception as exc:
        raise _map_sarvam_cloning_exception(exc, "create_voice") from exc

    data = getattr(response, "data", None)
    voice_id = (getattr(data, "voice_id", None) or "").strip()
    if not voice_id:
        raise VoiceCloningError(
            "VOICE_ID_MISSING",
            "Sarvam create_voice succeeded but did not return a voice_id.",
            status_code=502,
        )

    return ClonedVoiceCreationResult(
        voice_id=voice_id,
        voice_name=clean_name,
        status=str(getattr(data, "status", None) or getattr(response, "status", "ready")),
        reference_language=canonical_lang,
        language_code=lang_code,
        reference_text=getattr(data, "reference_text", None),
        background_noise_removed=getattr(data, "background_noise_removed", None),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


async def list_cloned_voices() -> List[Dict[str, Any]]:
    """List saved voices from the Sarvam voice library without storing audio bytes."""
    api_key = _require_sarvam_key()
    client = _get_voice_cloning_client(api_key, settings.SARVAM_TIMEOUT_SECONDS)
    try:
        res = await asyncio.wait_for(
            client.voice_cloning.list_voices(),
            timeout=settings.SARVAM_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        raise _map_sarvam_cloning_exception(exc, "list_voices") from exc

    data = getattr(res, "data", None)
    voices = getattr(data, "voices", None) or []
    return [
        {
            "voice_id": getattr(v, "voice_id", None),
            "name": getattr(v, "name", None),
            "language": getattr(v, "language", None),
            "status": getattr(v, "status", None),
        }
        for v in voices
        if getattr(v, "voice_id", None)
    ]


async def get_cloned_voice(voice_id: str) -> Dict[str, Any]:
    """Fetch metadata for one Sarvam cloned voice by voice_id."""
    clean_id = (voice_id or "").strip()
    if not clean_id:
        raise VoiceCloningError("MISSING_VOICE_ID", "voice_id is required.")
    api_key = _require_sarvam_key()
    client = _get_voice_cloning_client(api_key, settings.SARVAM_TIMEOUT_SECONDS)
    try:
        res = await asyncio.wait_for(
            client.voice_cloning.get_voice(clean_id),
            timeout=settings.SARVAM_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        raise _map_sarvam_cloning_exception(exc, "get_voice") from exc

    data = getattr(res, "data", None)
    return {
        "voice_id": getattr(data, "voice_id", clean_id),
        "name": getattr(data, "name", None),
        "language": getattr(data, "language", None),
        "status": getattr(data, "status", None),
        "reference_text": getattr(data, "reference_text", None),
    }


async def delete_cloned_voice(voice_id: str) -> None:
    """Delete a cloned voice from Sarvam's voice library."""
    clean_id = (voice_id or "").strip()
    if not clean_id:
        raise VoiceCloningError("MISSING_VOICE_ID", "voice_id is required.")
    api_key = _require_sarvam_key()
    client = _get_voice_cloning_client(api_key, settings.SARVAM_TIMEOUT_SECONDS)
    try:
        await asyncio.wait_for(
            client.voice_cloning.delete_voice(clean_id),
            timeout=settings.SARVAM_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        raise _map_sarvam_cloning_exception(exc, "delete_voice") from exc


async def synthesize_cloned_speech(
    text: str,
    *,
    voice_id: str,
    language: str = "English",
    output_audio_codec: str = "mp3",
    sample_rate: int = 24000,
    pace: Optional[float] = None,
    enable_text_normalization: bool = True,
) -> ClonedSpeechResult:
    """Synthesize speech in English, Telugu, or Hindi via Sarvam voice_cloning.convert."""
    clean_voice_id = (voice_id or "").strip()
    if not clean_voice_id:
        raise VoiceCloningError("MISSING_VOICE_ID", "A valid Sarvam cloned voice_id is required.")

    effective_pace = resolve_cloning_pace(pace)
    _canonical_lang, lang_code = resolve_cloning_language_code(language)
    chunks = split_clone_tts_text(text)
    if not chunks:
        raise VoiceCloningError("EMPTY_TTS_TEXT", "Cannot synthesize empty text.")

    codec = (output_audio_codec or "mp3").strip().lower()
    if codec not in {"mp3", "wav", "linear16", "mulaw", "alaw", "opus", "flac", "aac"}:
        raise VoiceCloningError("INVALID_AUDIO_CODEC", f"Unsupported audio codec '{output_audio_codec}'.")

    api_key = _require_sarvam_key()
    t0 = time.perf_counter()
    audio_segments: List[bytes] = []
    last_request_id: Optional[str] = None
    total_duration = 0.0
    has_duration = False

    client = _get_voice_cloning_client(
        api_key,
        max(settings.SARVAM_TIMEOUT_SECONDS, 30.0),
    )

    for segment in chunks:
        response = None
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = await asyncio.wait_for(
                    client.voice_cloning.convert(
                        text=segment,
                        voice_id=clean_voice_id,
                        language_code=lang_code,
                        pace=effective_pace,
                        output_audio_codec=codec,
                        speech_sample_rate=sample_rate,
                        enable_text_normalization=enable_text_normalization,
                    ),
                    timeout=max(settings.SARVAM_TIMEOUT_SECONDS, 30.0),
                )
                break
            except asyncio.TimeoutError as exc:
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(0.3 * (2**attempt))
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                if attempt < 2 and any(t in err_str for t in ("429", "502", "503", "504", "timeout")):
                    await asyncio.sleep(0.35 * (2**attempt))
                    continue
                raise _map_sarvam_cloning_exception(exc, "convert") from exc

        if response is None:
            raise _map_sarvam_cloning_exception(last_exc or TimeoutError(), "convert")

        b64 = getattr(response, "audio_b64", None) or getattr(response, "audio", None)
        if not b64:
            raise VoiceCloningError(
                "SARVAM_VOICE_CLONING_EMPTY",
                "Sarvam voice_cloning.convert returned no audio data.",
                status_code=502,
            )
        audio_segments.append(base64.b64decode(b64))
        last_request_id = getattr(response, "request_id", None) or last_request_id
        dur = getattr(response, "audio_duration", None)
        if isinstance(dur, (int, float)):
            total_duration += float(dur)
            has_duration = True

    media_type_map = {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "aac": "audio/aac",
        "flac": "audio/flac",
        "opus": "audio/opus",
    }
    return ClonedSpeechResult(
        audio_bytes=b"".join(audio_segments),
        media_type=media_type_map.get(codec, "application/octet-stream"),
        provider="sarvam_voice_cloning",
        voice_id=clean_voice_id,
        language_code=lang_code,
        sample_rate=sample_rate,
        audio_duration=round(total_duration, 3) if has_duration else None,
        request_id=last_request_id,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


async def stream_cloned_speech(
    text: str,
    *,
    voice_id: str,
    language: str = "English",
    output_audio_codec: str = "mp3",
    sample_rate: int = 24000,
    pace: Optional[float] = None,
    enable_text_normalization: bool = True,
) -> AsyncIterator[bytes]:
    """Stream raw audio chunks via Sarvam voice_cloning.convert_stream."""
    clean_voice_id = (voice_id or "").strip()
    if not clean_voice_id:
        raise VoiceCloningError("MISSING_VOICE_ID", "A valid Sarvam cloned voice_id is required.")

    effective_pace = resolve_cloning_pace(pace)
    _canonical_lang, lang_code = resolve_cloning_language_code(language)
    chunks = split_clone_tts_text(text)
    if not chunks:
        raise VoiceCloningError("EMPTY_TTS_TEXT", "Cannot synthesize empty text.")

    codec = (output_audio_codec or "mp3").strip().lower()
    api_key = _require_sarvam_key()
    client = _get_voice_cloning_client(
        api_key,
        max(settings.SARVAM_TIMEOUT_SECONDS, 30.0),
    )

    try:
        for segment in chunks:
            async for audio_chunk in client.voice_cloning.convert_stream(
                text=segment,
                voice_id=clean_voice_id,
                language_code=lang_code,
                pace=effective_pace,
                output_audio_codec=codec,
                speech_sample_rate=sample_rate,
                enable_text_normalization=enable_text_normalization,
            ):
                if audio_chunk:
                    yield audio_chunk
    except Exception as exc:
        raise _map_sarvam_cloning_exception(exc, "convert_stream") from exc


async def synthesize_cloned_speech_streamed(
    text: str,
    *,
    voice_id: str,
    language: str = "English",
    output_audio_codec: str = "mp3",
    sample_rate: int = 24000,
    pace: Optional[float] = None,
    enable_text_normalization: bool = True,
) -> ClonedSpeechResult:
    """Synthesize cloned speech using convert_stream for lower first-byte latency, with convert fallback."""
    effective_pace = resolve_cloning_pace(pace)
    t0 = time.perf_counter()
    _canonical, lang_code = resolve_cloning_language_code(language)
    codec = (output_audio_codec or "mp3").strip().lower()
    if codec == "mp3":
        try:
            chunks: List[bytes] = []
            async for chunk in stream_cloned_speech(
                text,
                voice_id=voice_id,
                language=language,
                output_audio_codec=codec,
                sample_rate=sample_rate,
                pace=effective_pace,
                enable_text_normalization=enable_text_normalization,
            ):
                if chunk:
                    chunks.append(chunk)
            audio_bytes = b"".join(chunks)
            if audio_bytes:
                return ClonedSpeechResult(
                    audio_bytes=audio_bytes,
                    media_type="audio/mpeg",
                    provider="sarvam_voice_cloning",
                    voice_id=voice_id,
                    language_code=lang_code,
                    sample_rate=sample_rate,
                    audio_duration=None,
                    request_id=None,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        except Exception:
            pass

    return await synthesize_cloned_speech(
        text,
        voice_id=voice_id,
        language=language,
        output_audio_codec=codec,
        sample_rate=sample_rate,
        pace=effective_pace,
        enable_text_normalization=enable_text_normalization,
    )


async def stream_cloned_speech_websocket(
    text_segments: AsyncIterator[str],
    *,
    voice_id: str,
    language: str = "English",
    sample_rate: int = 24000,
    output_audio_codec: str = "mp3",
    pace: Optional[float] = None,
) -> AsyncIterator[Tuple[bytes, str, str]]:
    """Stream text segments into Sarvam voice_cloning_streaming WS and yield audio chunks."""
    from sarvamai import (
        VoiceCloningConfigureConnection,
        VoiceCloningConfigureConnectionData,
        VoiceCloningSendText,
        VoiceCloningSendTextData,
    )
    from sarvamai.types.flush_signal import FlushSignal

    clean_voice_id = (voice_id or "").strip()
    if not clean_voice_id:
        raise VoiceCloningError("MISSING_VOICE_ID", "A valid Sarvam cloned voice_id is required.")

    effective_pace = resolve_cloning_pace(pace)
    _canonical_lang, lang_code = resolve_cloning_language_code(language)
    api_key = _require_sarvam_key()
    media_type = "audio/wav" if output_audio_codec == "wav" else "audio/mpeg"

    client = _get_voice_cloning_client(api_key, settings.SARVAM_TIMEOUT_SECONDS)
    async with client.voice_cloning_streaming.connect(send_completion_event="true") as ws:
        await ws.configure(
            VoiceCloningConfigureConnection(
                data=VoiceCloningConfigureConnectionData(
                    target_language_code=lang_code,
                    voice_id=clean_voice_id,
                    pace=effective_pace,
                    speech_sample_rate=sample_rate,
                    output_audio_codec=output_audio_codec,
                    min_buffer_size=35,
                    max_chunk_length=120,
                )
            )
        )

        async def _sender() -> None:
            async for seg in text_segments:
                for piece in split_clone_tts_text(seg, max_chars=MAX_CLONE_CONVERT_CHARS):
                    await ws.convert(VoiceCloningSendText(data=VoiceCloningSendTextData(text=piece)))
            await ws.flush(FlushSignal())

        send_task = asyncio.create_task(_sender())
        try:
            async for msg in ws:
                msg_type = getattr(msg, "type", None) or (msg.get("type") if isinstance(msg, dict) else None)
                data = getattr(msg, "data", None) if not isinstance(msg, dict) else msg.get("data")
                if msg_type == "audio" and data is not None:
                    b64 = getattr(data, "audio", None) or (data.get("audio") if isinstance(data, dict) else None)
                    if b64:
                        yield base64.b64decode(b64), media_type, clean_voice_id
                elif msg_type == "event" and data is not None:
                    ev = getattr(data, "event_type", None) or (data.get("event_type") if isinstance(data, dict) else None)
                    if ev == "final":
                        break
        finally:
            if not send_task.done():
                send_task.cancel()
                try:
                    await send_task
                except asyncio.CancelledError:
                    pass
