"""Sarvam AI Saaras v4 Speech-to-Text service (plain audio/language/model only, realtime WebSocket streaming)."""

import asyncio
import base64
import difflib
import io
import json
import logging
import os
import re
import time
import wave
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from sarvamai import AsyncSarvamAI
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import refresh_sarvam_api_key_from_env, settings
from app.models.customer import Customer
from app.models.knowledge_document import KnowledgeDocument
from app.services.voice_orchestrator import SUPPORTED_LANGUAGES, resolve_effective_language, validate_language

_SARVAM_STT_CLIENTS: Dict[Tuple[int, str, int, float], AsyncSarvamAI] = {}
_KEYTERMS_CACHE: Dict[str, Tuple[float, List[str]]] = {}
_CUSTOMER_NAMES_CACHE: Dict[str, Tuple[float, List[str]]] = {}
_STT_META_CACHE_TTL_SECONDS = 30.0


def invalidate_stt_metadata_caches() -> None:
    _KEYTERMS_CACHE.clear()
    _CUSTOMER_NAMES_CACHE.clear()


def _db_bind_key(db: Optional[Session]) -> str:
    if db is None:
        return "__none__"
    try:
        bind = db.get_bind()
        return f"{getattr(bind, 'url', 'default')}#{id(bind)}"
    except Exception:
        return "default"


def _get_sarvam_stt_client(api_key: str) -> AsyncSarvamAI:
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    timeout = float(settings.SARVAM_TIMEOUT_SECONDS)
    key = (loop_id, api_key, id(AsyncSarvamAI), timeout)
    client = _SARVAM_STT_CLIENTS.get(key)
    if client is not None:
        return client
    client = AsyncSarvamAI(api_subscription_key=api_key, timeout=timeout)
    if len(_SARVAM_STT_CLIENTS) > 8:
        _SARVAM_STT_CLIENTS.clear()
    _SARVAM_STT_CLIENTS[key] = client
    return client


def warm_stt_client() -> None:
    api_key = (settings.SARVAM_API_KEY or "").strip()
    if api_key:
        _get_sarvam_stt_client(api_key)

SARVAM_LANGUAGE_CODES: Dict[str, str] = {
    "English": "en-IN",
    "Telugu": "te-IN",
    "Hindi": "en-IN",  # Hindi STT path disabled: route Hindi callers to simple English replies
    "Auto": "te-IN",
}

SARVAM_CODE_TO_LANGUAGE: Dict[str, str] = {
    "en": "English",
    "en-in": "English",
    "te": "Telugu",
    "te-in": "Telugu",
    "hi": "English",
    "hi-in": "English",
}

# Intentionally empty: passing product/plan/place hints to Saaras v4 causes STT hallucinations.
DEFAULT_DOMAIN_KEYTERMS: List[str] = []

_STT_LOGGER = logging.getLogger("heits.sarvam_stt")
_DEBUG_AUDIO_DIR = Path(__file__).resolve().parents[3] / "debug_audio"
_HALLUCINATED_PLAN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("myshopzzy", re.compile(r"\bmyshopz+y\b|మై\s*షాప్", re.IGNORECASE)),
    ("pro_plan", re.compile(r"\bpro\s+plan\b", re.IGNORECASE)),
    ("advance_plan", re.compile(r"\badvance\s+plan\b", re.IGNORECASE)),
    ("international_plan", re.compile(r"\binternational\s+plan\b", re.IGNORECASE)),
    ("cod", re.compile(r"\bcod\b|cash\s+on\s+delivery", re.IGNORECASE)),
    ("shipmozo", re.compile(r"\bshipmozo\b", re.IGNORECASE)),
    ("shiprocket", re.compile(r"\bshiprocket\b", re.IGNORECASE)),
    ("gst", re.compile(r"\bgst\b", re.IGNORECASE)),
    ("visitor", re.compile(r"\b(?:web\s+voice\s+)?visitor\b", re.IGNORECASE)),
    ("structured", re.compile(r"\bstructured\b", re.IGNORECASE)),
)


def detect_stt_hallucination(
    transcript: str,
    *,
    last_question_asked: Optional[str] = None,
    duration_seconds: Optional[float] = None,
) -> Tuple[bool, Optional[str]]:
    """Flag any transcript containing >=2 hallucination/KB terms as low-confidence and unusable."""
    clean = " ".join((transcript or "").strip().split())
    if not clean:
        return False, None
    matched = [name for name, pat in _HALLUCINATED_PLAN_PATTERNS if pat.search(clean)]
    if len(matched) < 2:
        return False, None

    word_cnt = len(re.sub(r"[.,!?।]+", " ", clean).split())
    has_poison_token = any(t in matched for t in ("visitor", "structured", "shipmozo"))
    has_real_compare_question = (
        not has_poison_token
        and "?" in clean
        and len(matched) == 2
        and set(matched) <= {"pro_plan", "advance_plan", "cod", "shiprocket", "gst"}
        and any(k in clean.lower() for k in ("difference", "compare", "తేడా", "which", "ఏది", "price", "ఎంత", "ఉందా", "available"))
        and word_cnt >= 4
    )
    if not has_real_compare_question:
        reason = f"kb_hallucination(hits={','.join(matched)},words={word_cnt})"
        _STT_LOGGER.warning(
            "STT_LOW_CONFIDENCE reason=%s last_q=%r dur_s=%s transcript=%r",
            reason,
            last_question_asked,
            duration_seconds,
            clean,
        )
        return True, reason
    return False, None


def save_debug_stt_turn(
    conversation_id: Any,
    turn_seq: int,
    audio_bytes: Optional[bytes],
    *,
    audio_mime: str = "audio/wav",
    sample_rate: int = 16000,
    transcript: str = "",
    stt_config: Optional[Dict[str, Any]] = None,
    low_confidence: bool = False,
    low_confidence_reason: Optional[str] = None,
    force: bool = False,
) -> Optional[str]:
    """Persist raw customer turn audio and metadata to debug_audio/<call_id>_<turn>.wav for replay auditing."""
    if not audio_bytes:
        return None
    if not force and os.getenv("PYTEST_CURRENT_TEST") is not None:
        return None
    try:
        dbg_dir = Path(os.getenv("STT_DEBUG_AUDIO_DIR") or _DEBUG_AUDIO_DIR)
        dbg_dir.mkdir(parents=True, exist_ok=True)
        safe_call = re.sub(r"[^A-Za-z0-9_\-]", "_", str(conversation_id or "call"))[:48]
        stem = f"{safe_call}_{int(turn_seq)}"
        mime_low = (audio_mime or "audio/wav").lower()
        if mime_low.startswith("audio/pcm") or (not audio_bytes[:4] == b"RIFF" and "wav" in mime_low):
            ext = "wav"
            buf = io.BytesIO()
            usable = len(audio_bytes) - (len(audio_bytes) % 2)
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate or 16000))
                wf.writeframes(audio_bytes[:usable])
            out_bytes = buf.getvalue()
        elif audio_bytes[:4] == b"RIFF" or "wav" in mime_low:
            ext = "wav"
            out_bytes = audio_bytes
        elif "webm" in mime_low:
            ext = "webm"
            out_bytes = audio_bytes
        elif "mpeg" in mime_low or "mp3" in mime_low:
            ext = "mp3"
            out_bytes = audio_bytes
        else:
            ext = "wav"
            out_bytes = audio_bytes

        audio_path = dbg_dir / f"{stem}.{ext}"
        meta_path = dbg_dir / f"{stem}.json"
        audio_path.write_bytes(out_bytes)
        meta = {
            "call_id": str(conversation_id),
            "turn": int(turn_seq),
            "audio_file": str(audio_path),
            "audio_mime": audio_mime,
            "sample_rate": int(sample_rate or 16000),
            "transcript": transcript,
            "low_confidence": bool(low_confidence),
            "low_confidence_reason": low_confidence_reason,
            "stt_config": stt_config or {},
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(audio_path)
    except Exception as exc:
        _STT_LOGGER.debug("Failed saving debug_audio turn (%s)", exc.__class__.__name__)
        return None


def merge_stt_fragments(fragments: List[str]) -> str:
    """Deduplicate cumulative, repeated, sentence-split, punctuation-variant, and overlapping STT partial/final fragments."""
    merged: List[str] = []
    norm_clauses: List[str] = []

    def _norm(s: str) -> str:
        return re.sub(r"[\s,.\?!।]+", " ", (s or "").strip().lower()).strip()

    # Expand internal sentence boundaries so duplicate chunks inside one STT string are also caught
    expanded: List[str] = []
    for raw_f in fragments:
        txt_f = " ".join((raw_f or "").strip().split())
        if not txt_f:
            continue
        parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", txt_f) if p.strip()]
        expanded.extend(parts if parts else [txt_f])

    for clean_f in expanded:
        norm_f = _norm(clean_f)
        if not norm_f:
            continue
        norm_joined = _norm(" ".join(merged))
        if norm_joined and norm_f in norm_joined:
            continue
        # Catch near-duplicate clauses separated by another sentence (e.g. 'లేదు sir, website ఏమీ' repeated twice)
        dup_idx: Optional[int] = None
        for idx_c, prev_c in enumerate(norm_clauses):
            if norm_f == prev_c or norm_f in prev_c:
                dup_idx = -2
                break
            if difflib.SequenceMatcher(None, prev_c, norm_f).ratio() >= 0.78:
                dup_idx = idx_c
                break
        if dup_idx == -2:
            continue
        if dup_idx is not None:
            if len(norm_f) > len(norm_clauses[dup_idx]):
                merged[dup_idx] = clean_f
                norm_clauses[dup_idx] = norm_f
            continue
        if merged:
            norm_prev = _norm(merged[-1])
            if norm_f.startswith(norm_prev):
                merged[-1] = clean_f
                norm_clauses[-1] = norm_f
                continue
            if norm_prev.startswith(norm_f):
                continue
            prev_words = norm_prev.split()
            cur_words = norm_f.split()
            raw_cur_words = clean_f.split()
            overlap_k = 0
            max_k = min(len(prev_words), len(cur_words))
            for k in range(max_k, 1, -1):
                if prev_words[-k:] == cur_words[:k]:
                    overlap_k = k
                    break
            if overlap_k >= 2:
                tail = " ".join(raw_cur_words[overlap_k:]).strip()
                if tail:
                    merged.append(tail)
                    norm_clauses.append(_norm(tail))
                continue
        merged.append(clean_f)
        norm_clauses.append(norm_f)
    return " ".join(merged).strip()


def deduplicate_stt_transcript(text: str) -> str:
    """Remove duplicated STT partial/final clauses inside a single transcript string."""
    return merge_stt_fragments([text or ""])


def _resolve_stt_language_code(validated_lang: str, stt_mode: str) -> str:
    """Use Telugu code-mixed ('te-IN' with mode='codemix') for Auto/Tenglish; Hindi STT disabled."""
    if validated_lang == "Auto":
        return "te-IN"
    if validated_lang == "Hindi":
        return "unknown" if stt_mode == "codemix" else "en-IN"
    if validated_lang == "English" and stt_mode == "codemix":
        return "unknown"
    return SARVAM_LANGUAGE_CODES.get(validated_lang, "te-IN")


class SarvamSttError(Exception):
    """Structured error raised for invalid audio or Sarvam STT failures."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _infer_audio_filename_and_codec(audio_bytes: bytes) -> tuple[str, str]:
    header = audio_bytes[:16]
    if header.startswith(b"RIFF") and b"WAVE" in header:
        return "speech.wav", "wav"
    if header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "speech.mp3", "mp3"
    if header.startswith(b"OggS"):
        return "speech.ogg", "ogg"
    if header.startswith(b"\x1aE\xdf\xa3"):
        return "speech.webm", "webm"
    if header.startswith(b"fLaC"):
        return "speech.flac", "flac"
    return "speech.webm", "webm"


def collect_contextual_keyterms(db: Optional[Session], *, limit: int = 50) -> List[str]:
    """Disabled: product, plan, KB, and place keyterms are not sent to STT to prevent keyword hallucinations."""
    return []


_TEST_LEAD_TOKENS = (
    "e2e",
    "test",
    "tester",
    "consecutive",
    "heits admin",
    "myshopzzy admin",
    "web visitor",
    "web voice visitor",
    "website visitor",
    "busy e2e",
    "insta e2e",
    "existing site",
    "price obj",
    "multilingual int",
)


def _is_test_or_generic_customer_record(name: Optional[str], external_id: Optional[str] = None) -> bool:
    clean = (name or "").strip().lower()
    ext = (external_id or "").strip().lower()
    if not clean:
        return True
    if ext.startswith(("e2e-", "test-", "web-voice-visitor")):
        return True
    return any(tok in clean for tok in _TEST_LEAD_TOKENS)


def detect_ambiguous_customer_name(
    transcript: str,
    db: Optional[Session],
    *,
    allow_name_ambiguity: bool = True,
) -> Optional[Dict[str, str]]:
    """Fuzzy customer name ambiguity banner has been disabled permanently."""
    return None


def _normalize_sarvam_lang(code: Optional[str], fallback: str, text: str) -> tuple[str, Optional[str]]:
    norm = (code or "").strip().lower()
    if norm in SARVAM_CODE_TO_LANGUAGE:
        return SARVAM_CODE_TO_LANGUAGE[norm], norm
    short = norm.split("-")[0].split("_")[0]
    if short in SARVAM_CODE_TO_LANGUAGE:
        return SARVAM_CODE_TO_LANGUAGE[short], norm
    resolved = resolve_effective_language(
        "Auto",
        text_sample=text,
        detected_code=short or None,
        fallback_language=fallback,
    )
    return resolved, (norm or None)


def get_sarvam_stt_status() -> Dict[str, Any]:
    """Return Sarvam Saaras v4 STT configuration and readiness without exposing API keys."""
    configured = bool((settings.SARVAM_API_KEY or "").strip())
    return {
        "provider": "sarvam",
        "model": settings.SARVAM_STT_MODEL,
        "mode": settings.SARVAM_STT_MODE,
        "local": False,
        "configured": configured,
        "ready": configured,
        "status": "Ready" if configured else "Missing SARVAM_API_KEY",
        "realtime_streaming_supported": True,
        "keyterm_prompting_supported": True,
        "auto_detect_supported": True,
        "max_audio_bytes": settings.SARVAM_MAX_AUDIO_BYTES,
        "max_duration_seconds": settings.SARVAM_MAX_DURATION_SECONDS,
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
    }


async def transcribe_sarvam_audio(
    audio_bytes: bytes,
    *,
    language: str = "Auto",
    fallback_language: str = "English",
    mode: Optional[str] = None,
    keyterms: Optional[List[str]] = None,
    db: Optional[Session] = None,
    input_audio_codec: Optional[str] = None,
    allow_name_ambiguity: bool = True,
) -> Dict[str, Any]:
    """Transcribe audio bytes asynchronously via plain Sarvam Saaras v4 (no prompts, keyterms, or hints)."""
    if not audio_bytes or len(audio_bytes) < 64:
        raise SarvamSttError("EMPTY_AUDIO", "No audio was received. Please speak again.")
    if len(audio_bytes) > settings.SARVAM_MAX_AUDIO_BYTES:
        raise SarvamSttError("AUDIO_TOO_LARGE", "Audio clip exceeds the maximum allowed upload size.")

    api_key = (settings.SARVAM_API_KEY or "").strip()
    if not api_key:
        raise SarvamSttError(
            "SARVAM_API_KEY_MISSING",
            "SARVAM_API_KEY is not configured in backend/.env.",
        )

    validated = validate_language(language, allow_auto=True)
    stt_mode = mode or settings.SARVAM_STT_MODE or "codemix"
    lang_code = _resolve_stt_language_code(validated, stt_mode)
    filename, detected_codec = _infer_audio_filename_and_codec(audio_bytes)
    codec = input_audio_codec or detected_codec
    rest_config_log: Dict[str, Any] = {
        "model": settings.SARVAM_STT_MODEL,
        "mode": stt_mode,
        "language_code": lang_code,
        "input_audio_codec": codec,
        "filename": filename,
        "bytes": len(audio_bytes),
    }
    _STT_LOGGER.info(
        "STT_RAW_REQUEST_CONFIG path=rest config=%s",
        json.dumps(rest_config_log, ensure_ascii=False),
    )

    t0 = time.perf_counter()
    last_exc: Optional[Exception] = None
    response = None

    for attempt in range(3):
        try:
            client = _get_sarvam_stt_client(api_key)
            file_tuple = (filename, io.BytesIO(audio_bytes))
            kwargs: Dict[str, Any] = {
                "file": file_tuple,
                "model": settings.SARVAM_STT_MODEL,
                "mode": stt_mode,
                "language_code": lang_code,
            }
            if codec:
                kwargs["input_audio_codec"] = codec
            response = await asyncio.wait_for(
                client.speech_to_text.transcribe(**kwargs),
                timeout=settings.SARVAM_TIMEOUT_SECONDS,
            )
            break
        except asyncio.TimeoutError as exc:
            last_exc = exc
            if attempt < 2:
                await asyncio.sleep(0.35 * (2**attempt))
        except Exception as exc:
            last_exc = exc
            err_str = str(exc).lower()
            is_auth_or_quota = any(
                token in err_str
                for token in ("401", "402", "403", "unauthorized", "invalid api key", "credits exhausted", "insufficient")
            )
            if attempt == 0 and is_auth_or_quota:
                refreshed = refresh_sarvam_api_key_from_env(api_key)
                if refreshed:
                    api_key = refreshed
                    continue
            if any(token in err_str for token in ("402", "credits exhausted", "insufficient")):
                raise SarvamSttError(
                    "SARVAM_CREDITS_EXHAUSTED",
                    "Sarvam API credits exhausted (402). Top up credits or update SARVAM_API_KEY in backend/.env.",
                ) from exc
            if any(token in err_str for token in ("401", "403", "unauthorized", "invalid api key")):
                raise SarvamSttError(
                    "INVALID_SARVAM_API_KEY",
                    "Sarvam API key was rejected. Check SARVAM_API_KEY in backend/.env.",
                ) from exc
            if attempt < 2 and any(token in err_str for token in ("429", "502", "503", "504", "timeout")):
                await asyncio.sleep(0.4 * (2**attempt))
                continue
            raise SarvamSttError(
                "SARVAM_STT_FAILED",
                f"Sarvam STT request failed ({exc.__class__.__name__}).",
            ) from exc

    if response is None:
        raise SarvamSttError(
            "SARVAM_STT_TIMEOUT",
            f"Sarvam STT timed out after retries ({last_exc.__class__.__name__}).",
        )

    stt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw_transcript_unmodified = getattr(response, "transcript", None)
    raw_lang_resp = getattr(response, "language_code", None)
    _STT_LOGGER.info(
        "STT_RAW_RESPONSE path=rest model=%s raw_transcript=%r detected_lang=%s stt_ms=%s",
        settings.SARVAM_STT_MODEL,
        raw_transcript_unmodified,
        raw_lang_resp,
        stt_ms,
    )
    raw_transcript = (raw_transcript_unmodified or "").strip()
    if not raw_transcript:
        raise SarvamSttError("EMPTY_SPEECH", "No speech was detected in the recording. Please try again.")

    resolved_lang, raw_lang_code = _normalize_sarvam_lang(
        raw_lang_resp,
        fallback_language,
        raw_transcript,
    )
    ambiguous = detect_ambiguous_customer_name(
        raw_transcript,
        db,
        allow_name_ambiguity=allow_name_ambiguity,
    )

    return {
        "text": raw_transcript,
        "raw_transcript": raw_transcript,
        "request_config": rest_config_log,
        "language": resolved_lang,
        "requested_language": validated,
        "detected_language": raw_lang_code,
        "language_probability": 1.0,
        "duration_seconds": None,
        "processing_seconds": round(stt_ms / 1000.0, 3),
        "stt_ms": stt_ms,
        "provider": "sarvam",
        "model": settings.SARVAM_STT_MODEL,
        "keyterms_count": 0,
        "ambiguous_entity": ambiguous,
    }


async def transcribe_sarvam_pcm(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 8000,
    language: str = "Auto",
    db: Optional[Session] = None,
    denoise: bool = True,
) -> Optional[str]:
    """Wrap raw 16-bit mono PCM bytes as WAV (with non-destructive DC/hum filter) and transcribe via Sarvam Saaras v4."""
    if not pcm_bytes:
        return None
    if denoise:
        from app.services.telephony.call_audio_service import preprocess_pcm_speech

        pcm_bytes = preprocess_pcm_speech(pcm_bytes, sample_rate=sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    result = await transcribe_sarvam_audio(
        buf.getvalue(),
        language=language,
        db=db,
        input_audio_codec="wav",
    )
    return result["text"]


class SarvamStreamingSttSession:
    """Async realtime WebSocket wrapper around plain Sarvam Saaras v4 speech_to_text_streaming (no keyterms or prompts)."""

    def __init__(
        self,
        *,
        language: str = "Auto",
        keyterms: Optional[List[str]] = None,
        sample_rate: int = 16000,
        input_audio_codec: str = "wav",
        high_vad_sensitivity: bool = True,
        on_partial: Optional[Callable[[str], Awaitable[None]]] = None,
        on_vad_signal: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> None:
        self.language = validate_language(language, allow_auto=True)
        self.keyterms: List[str] = []  # Never send keyterms/hints to live streaming STT
        self.sample_rate = int(sample_rate)
        self.input_audio_codec = input_audio_codec
        self.high_vad_sensitivity = high_vad_sensitivity
        self.on_partial = on_partial
        self.on_vad_signal = on_vad_signal
        self._ctx_mgr = None
        self._ws = None
        self._recv_task: Optional[asyncio.Task] = None
        self._final_transcripts: List[str] = []
        self._raw_transcripts: List[str] = []
        self.request_config: Dict[str, Any] = {}
        self._last_lang: Optional[str] = None
        self._done_event = asyncio.Event()
        self._audio_sent = False

    async def __aenter__(self) -> "SarvamStreamingSttSession":
        api_key = (
            refresh_sarvam_api_key_from_env(settings.SARVAM_API_KEY)
            or settings.SARVAM_API_KEY
            or ""
        ).strip()
        if not api_key:
            raise SarvamSttError("SARVAM_API_KEY_MISSING", "SARVAM_API_KEY is not configured.")
        client = _get_sarvam_stt_client(api_key)
        stt_mode = settings.SARVAM_STT_MODE or "codemix"
        lang_code = _resolve_stt_language_code(self.language, stt_mode)
        ws_kwargs: Dict[str, Any] = {
            "language_code": lang_code,
            "model": settings.SARVAM_STT_MODEL,
            "mode": stt_mode,
            "sample_rate": str(self.sample_rate),
            "high_vad_sensitivity": "true" if self.high_vad_sensitivity else "false",
            "vad_signals": "true",
            "flush_signal": "true",
            "input_audio_codec": self.input_audio_codec,
        }
        self.request_config = dict(ws_kwargs)
        _STT_LOGGER.info(
            "STT_RAW_REQUEST_CONFIG path=ws_stream config=%s",
            json.dumps(self.request_config, ensure_ascii=False),
        )
        self._ctx_mgr = client.speech_to_text_streaming.connect(**ws_kwargs)
        self._ws = await self._ctx_mgr.__aenter__()
        self._recv_task = asyncio.create_task(self._read_loop())
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        if self._ctx_mgr is not None:
            await self._ctx_mgr.__aexit__(exc_type, exc, tb)

    @property
    def is_alive(self) -> bool:
        return bool(
            self._ws is not None
            and (self._recv_task is None or not self._recv_task.done())
        )

    def reset_utterance(self) -> None:
        """Reset transcript accumulators between turns while keeping the continuous STT WS open."""
        self._final_transcripts.clear()
        self._raw_transcripts.clear()
        self._audio_sent = False
        self._done_event = asyncio.Event()

    async def _read_loop(self) -> None:
        try:
            async for msg in self._ws:
                msg_type = getattr(msg, "type", None) or (msg.get("type") if isinstance(msg, dict) else None)
                data = getattr(msg, "data", None) if not isinstance(msg, dict) else msg.get("data")
                if msg_type == "events" and data is not None and self.on_vad_signal:
                    sig = getattr(data, "signal_type", None) or (data.get("signal_type") if isinstance(data, dict) else None)
                    if sig:
                        await self.on_vad_signal(str(sig))
                elif msg_type == "data" and data is not None:
                    text = getattr(data, "transcript", None) or (data.get("transcript") if isinstance(data, dict) else None)
                    lang = getattr(data, "language_code", None) or (data.get("language_code") if isinstance(data, dict) else None)
                    _STT_LOGGER.info(
                        "STT_RAW_RESPONSE path=ws_stream model=%s raw_transcript=%r detected_lang=%s",
                        settings.SARVAM_STT_MODEL,
                        text,
                        lang,
                    )
                    if lang:
                        self._last_lang = str(lang)
                    if text:
                        self._raw_transcripts.append(str(text))
                        cand = str(text).strip()
                        merged_now = merge_stt_fragments([*self._final_transcripts, cand])
                        self._final_transcripts = [merged_now] if merged_now else []
                        if self.on_partial:
                            await self.on_partial(cand)
                        self._done_event.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._done_event.set()

    async def send_audio(self, raw_audio: bytes, *, encoding: str = "audio/wav", sample_rate: Optional[int] = None) -> None:
        if not self._ws or not raw_audio:
            return
        self._audio_sent = True
        b64 = base64.b64encode(raw_audio).decode("ascii")
        await self._ws.transcribe(audio=b64, encoding=encoding, sample_rate=int(sample_rate or self.sample_rate))

    async def flush_and_collect(self, *, timeout_seconds: float = 2.0) -> tuple[str, Optional[str]]:
        if not self._ws or not self._audio_sent:
            return "", None
        await self._ws.flush()
        try:
            await asyncio.wait_for(self._done_event.wait(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            pass
        return merge_stt_fragments(self._final_transcripts), self._last_lang
