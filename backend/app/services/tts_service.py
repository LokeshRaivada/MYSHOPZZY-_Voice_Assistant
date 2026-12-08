"""Pluggable Text-to-Speech service supporting local offline Piper neural TTS, browser SpeechSynthesis, and legacy telephony."""

import asyncio
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import wave

import edge_tts

from app.core.config import settings
from app.services.voice_orchestrator import SUPPORTED_LANGUAGES, validate_language

_LANG_PREFIX_MAP = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
}


@dataclass
class TtsSynthesisResult:
    """Normalized audio output returned by server-side TTS adapters."""

    audio_bytes: bytes
    media_type: str
    provider: str
    voice_id: Optional[str] = None
    sample_rate: Optional[int] = None
    latency_ms: Optional[float] = None


_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?:[.!?।॥]+|\n+)(?=\s|$)")


def extract_ready_tts_segment(buffer: str, *, flush: bool = False) -> Tuple[str, str]:
    """Extract the next speakable sentence/clause from an incremental LLM token buffer."""
    if not buffer:
        return "", ""

    if flush:
        clean = buffer.strip()
        return clean, ""

    for match in _SENTENCE_SPLIT_RE.finditer(buffer):
        end_idx = match.end()
        candidate = buffer[:end_idx].strip()
        # Avoid tiny fragments unless terminated by newline or clear exclamation/question
        if len(candidate) >= 16 or match.group(0).startswith(("\n", "!", "?", "।", "॥")):
            remainder = buffer[end_idx:].lstrip()
            return candidate, remainder

    # Fallback clause split for long run-on sentences so first audio chunk starts promptly
    if len(buffer) >= 120:
        for idx in range(min(len(buffer) - 1, 140), 55, -1):
            if buffer[idx] in {",", ";", ":"} and idx + 1 < len(buffer) and buffer[idx + 1].isspace():
                candidate = buffer[: idx + 1].strip()
                remainder = buffer[idx + 1 :].lstrip()
                return candidate, remainder

    return "", buffer


class TtsAdapterError(Exception):
    """Structured error raised when a configured TTS adapter cannot synthesize speech."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


class BaseTtsAdapter:
    """Common adapter interface so local or client TTS engines remain interchangeable."""

    provider_name: str = "base"
    is_local: bool = True

    def is_available(self) -> bool:
        return False

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "English",
        voice_id: Optional[str] = None,
    ) -> TtsSynthesisResult:
        raise NotImplementedError


class BrowserSpeechTtsAdapter(BaseTtsAdapter):
    """Signals browser-native SpeechSynthesis playback (handled directly on the client)."""

    provider_name = "browser"
    is_local = True

    def is_available(self) -> bool:
        return True

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "English",
        voice_id: Optional[str] = None,
    ) -> TtsSynthesisResult:
        raise TtsAdapterError(
            "CLIENT_SIDE_TTS",
            "Browser SpeechSynthesis handles playback locally in the client.",
        )


def _format_voice_label(stem: str, locale: str) -> str:
    """Build a friendly public display label from a Piper ONNX voice stem without paths."""
    parts = stem.split("-")
    speaker = parts[1].replace("_", " ").title() if len(parts) >= 2 else stem
    quality = parts[2] if len(parts) >= 3 else ""
    details = ", ".join(p for p in (locale, quality) if p)
    return f"{speaker} ({details})" if details else speaker


class PiperTtsAdapter(BaseTtsAdapter):
    """Local offline neural TTS adapter powered by piper-tts + ONNX Runtime (CPU)."""

    provider_name = "piper"
    is_local = True

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self._loaded_voices: Dict[str, Any] = {}

    def _models_root(self) -> Optional[Path]:
        models_dir = (settings.PIPER_VOICE_MODELS_DIR or "").strip()
        if not models_dir:
            return None
        root = Path(models_dir)
        return root if root.is_dir() else None

    def _discover_voice_records(self) -> Dict[str, Dict[str, Any]]:
        """Discover valid local Piper .onnx + .onnx.json pairs keyed by logical voice_id."""
        records: Dict[str, Dict[str, Any]] = {}
        root = self._models_root()

        candidates: List[Path] = []
        if root is not None:
            candidates.extend(sorted(root.rglob("*.onnx")))

        # Also check explicit per-language file paths if configured outside PIPER_VOICE_MODELS_DIR
        for explicit in (
            settings.PIPER_VOICE_EN,
            settings.PIPER_VOICE_TE,
            settings.PIPER_VOICE_HI,
        ):
            val = (explicit or "").strip()
            if val and (val.endswith(".onnx") or "/" in val or "\\" in val):
                p = Path(val)
                if p.is_file() and p not in candidates:
                    candidates.append(p)

        for onnx_path in candidates:
            json_path = Path(f"{onnx_path}.json")
            if not onnx_path.is_file() or not json_path.is_file():
                continue

            stem = onnx_path.stem
            prefix = stem.split("_")[0].split("-")[0].lower()
            lang_name = _LANG_PREFIX_MAP.get(prefix)
            if not lang_name:
                continue

            sample_rate = 22050
            locale = SUPPORTED_LANGUAGES[lang_name]["bcp47"]
            try:
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                sample_rate = int(meta.get("audio", {}).get("sample_rate") or 22050)
                espeak_voice = (meta.get("espeak", {}).get("voice") or "").strip()
                if espeak_voice:
                    locale = espeak_voice
            except Exception:
                pass

            records[stem] = {
                "voice_id": stem,
                "name": _format_voice_label(stem, locale),
                "language": lang_name,
                "locale": locale,
                "sample_rate": sample_rate,
                "onnx_path": onnx_path,
                "json_path": json_path,
            }
        return records

    def list_public_voices(self, language: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return safe voice metadata without exposing server filesystem paths."""
        records = self._discover_voice_records()
        target_lang = validate_language(language) if language else None
        public_list: List[Dict[str, Any]] = []
        for rec in records.values():
            if target_lang and rec["language"] != target_lang:
                continue
            public_list.append(
                {
                    "voice_id": rec["voice_id"],
                    "name": rec["name"],
                    "language": rec["language"],
                    "locale": rec["locale"],
                    "sample_rate": rec["sample_rate"],
                    "loaded": rec["voice_id"] in self._loaded_voices,
                    "local": True,
                }
            )
        return sorted(public_list, key=lambda v: (v["language"], v["name"]))

    def configured_languages(self) -> List[str]:
        langs = {rec["language"] for rec in self._discover_voice_records().values()}
        return [lang for lang in SUPPORTED_LANGUAGES if lang in langs]

    def loaded_voice_ids(self) -> List[str]:
        return sorted(self._loaded_voices.keys())

    def is_available(self) -> bool:
        try:
            import piper_tts.voice  # noqa: F401
        except ImportError:
            return False
        return len(self._discover_voice_records()) > 0

    def _resolve_voice_record(
        self, language: str, voice_id: Optional[str] = None
    ) -> Dict[str, Any]:
        validated_lang = validate_language(language)
        records = self._discover_voice_records()
        if not records:
            raise TtsAdapterError(
                "PIPER_NOT_CONFIGURED",
                "No local Piper ONNX voice models were found on the server.",
            )

        if voice_id:
            clean_id = voice_id.strip()
            if clean_id not in records:
                raise TtsAdapterError(
                    "PIPER_VOICE_NOT_FOUND",
                    f"Requested Piper voice '{clean_id}' is not available.",
                )
            return records[clean_id]

        per_lang_pref = {
            "English": (settings.PIPER_VOICE_EN or "").strip(),
            "Telugu": (settings.PIPER_VOICE_TE or "").strip(),
            "Hindi": (settings.PIPER_VOICE_HI or "").strip(),
        }.get(validated_lang, "")

        if per_lang_pref:
            pref_stem = Path(per_lang_pref).stem if per_lang_pref.endswith(".onnx") else per_lang_pref
            if pref_stem in records and records[pref_stem]["language"] == validated_lang:
                return records[pref_stem]

        matching = [r for r in records.values() if r["language"] == validated_lang]
        if not matching:
            raise TtsAdapterError(
                "PIPER_VOICE_MISSING",
                f"No local Piper voice model is installed for {validated_lang}.",
            )
        return sorted(matching, key=lambda r: r["voice_id"])[0]

    def _get_or_load_voice_sync(self, record: Dict[str, Any]) -> Any:
        """Lazy-load and cache PiperVoice in memory for repeated low-latency synthesis."""
        voice_id = record["voice_id"]
        if voice_id in self._loaded_voices:
            return self._loaded_voices[voice_id]

        with self._load_lock:
            if voice_id in self._loaded_voices:
                return self._loaded_voices[voice_id]

            try:
                from piper_tts.voice import PiperVoice
            except ImportError as exc:
                raise TtsAdapterError(
                    "PIPER_NOT_INSTALLED",
                    "piper-tts runtime is not installed on the backend.",
                ) from exc

            try:
                voice_obj = PiperVoice.load(
                    record["onnx_path"],
                    config_path=record["json_path"],
                    use_cuda=bool(settings.PIPER_USE_CUDA),
                )
            except Exception as exc:
                raise TtsAdapterError(
                    "PIPER_MODEL_LOAD_FAILED",
                    f"Failed to load local Piper voice '{voice_id}' ({exc.__class__.__name__}).",
                ) from exc

            self._loaded_voices[voice_id] = voice_obj
            return voice_obj

    def _synthesize_wav_sync(self, record: Dict[str, Any], clean_text: str) -> bytes:
        voice_obj = self._get_or_load_voice_sync(record)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice_obj.synthesize_wav(clean_text, wf)
        wav_bytes = buf.getvalue()
        if len(wav_bytes) <= 44:
            raise TtsAdapterError(
                "PIPER_EMPTY_AUDIO",
                "Local Piper synthesizer produced an empty audio stream.",
            )
        return wav_bytes

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "English",
        voice_id: Optional[str] = None,
    ) -> TtsSynthesisResult:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")
        if len(clean_text) > 3000:
            raise TtsAdapterError(
                "TEXT_TOO_LONG",
                "Text for speech synthesis exceeds maximum length of 3000 characters.",
            )

        record = self._resolve_voice_record(language, voice_id=voice_id)
        t0 = time.perf_counter()

        try:
            wav_bytes = await asyncio.wait_for(
                asyncio.to_thread(self._synthesize_wav_sync, record, clean_text),
                timeout=float(settings.PIPER_SYNTHESIS_TIMEOUT_SECONDS),
            )
        except asyncio.TimeoutError as exc:
            raise TtsAdapterError(
                "PIPER_TIMEOUT",
                "Local Piper speech synthesis exceeded timeout limit.",
            ) from exc
        except TtsAdapterError:
            raise
        except Exception as exc:
            raise TtsAdapterError(
                "PIPER_SYNTHESIS_FAILED",
                f"Local Piper synthesis failed ({exc.__class__.__name__}).",
            ) from exc

        return TtsSynthesisResult(
            audio_bytes=wav_bytes,
            media_type="audio/wav",
            provider="piper",
            voice_id=record["voice_id"],
            sample_rate=record["sample_rate"],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )


class EdgeTtsAdapter(BaseTtsAdapter):
    """Legacy edge-tts adapter preserved for Exotel telephony compatibility."""

    provider_name = "edge_tts"
    is_local = False

    def is_available(self) -> bool:
        return True

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "English",
        voice_id: Optional[str] = None,
    ) -> TtsSynthesisResult:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")

        validated_lang = validate_language(language)
        voice_name = voice_id or SUPPORTED_LANGUAGES[validated_lang]["tts_voice"]

        communicator = edge_tts.Communicate(clean_text, voice=voice_name)
        audio_buffer = io.BytesIO()
        async for chunk in communicator.stream():
            if chunk.get("type") == "audio":
                audio_buffer.write(chunk["data"])

        audio_bytes = audio_buffer.getvalue()
        if not audio_bytes:
            raise RuntimeError("TTS synthesizer produced empty audio output.")
        return TtsSynthesisResult(
            audio_bytes=audio_bytes,
            media_type="audio/mpeg",
            provider="edge_tts",
            voice_id=voice_name,
        )


_browser_adapter = BrowserSpeechTtsAdapter()
_piper_adapter = PiperTtsAdapter()
_edge_adapter = EdgeTtsAdapter()


def get_tts_status() -> Dict[str, Any]:
    """Return active TTS adapter status and safe public voice inventory."""
    provider = (settings.TTS_PROVIDER or "piper").strip().lower()
    if provider not in {"browser", "piper", "edge_tts"}:
        provider = "browser"

    piper_ready = _piper_adapter.is_available()
    effective_provider = provider
    if provider == "piper" and not piper_ready:
        effective_provider = "browser"

    return {
        "provider": effective_provider,
        "configured_provider": provider,
        "local": effective_provider in {"browser", "piper"},
        "browser_speech_synthesis": _browser_adapter.is_available(),
        "piper_ready": piper_ready,
        "piper_languages": _piper_adapter.configured_languages(),
        "loaded_models": _piper_adapter.loaded_voice_ids(),
        "voices": _piper_adapter.list_public_voices(),
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
    }


def list_piper_voices(language: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return public Piper voice metadata (no filesystem paths)."""
    return _piper_adapter.list_public_voices(language=language)


async def synthesize_piper_wav(
    text: str,
    *,
    language: str = "English",
    voice_id: Optional[str] = None,
) -> TtsSynthesisResult:
    """Synthesize offline neural WAV audio using the local Piper adapter."""
    return await _piper_adapter.synthesize(text, language=language, voice_id=voice_id)


async def synthesize_server_tts(
    text: str,
    *,
    language: str = "English",
    voice_id: Optional[str] = None,
    provider: Optional[str] = None,
) -> TtsSynthesisResult:
    """Synthesize server-side TTS using explicit provider or configured fallback."""
    chosen = (provider or "").strip().lower()
    if chosen == "piper":
        return await _piper_adapter.synthesize(
            text, language=language, voice_id=voice_id
        )
    if not chosen and (settings.TTS_PROVIDER or "").strip().lower() == "piper":
        # Preserve legacy MP3 /voice/tts callers only when edge_tts is requested; dedicated Piper routes always use Piper
        pass
    return await _edge_adapter.synthesize(text, language=language, voice_id=voice_id)


async def synthesize_speech_mp3(text: str, language: str = "English") -> bytes:
    """Backward-compatible helper returning MP3 bytes (used by Exotel telephony)."""
    result = await _edge_adapter.synthesize(text, language=language)
    return result.audio_bytes
