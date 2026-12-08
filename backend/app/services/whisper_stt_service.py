"""Local Speech-to-Text service powered by faster-whisper and PyAV (100% offline)."""

import asyncio
import io
import threading
import time
from typing import Any, Dict, Optional

import av
import numpy as np
from faster_whisper import WhisperModel

from app.core.config import settings
from app.services.voice_orchestrator import resolve_effective_language, validate_language

WHISPER_LANGUAGE_CODES: Dict[str, str] = {
    "English": "en",
    "Telugu": "te",
    "Hindi": "hi",
}

MIN_AUDIO_RMS = 0.004
DOMAIN_INITIAL_PROMPT = (
    "HEITS AI Voice Assistant, RAG, FastAPI, PostgreSQL, React, English, Telugu, Hindi."
)

_model_lock = threading.Lock()
_whisper_model: Optional[WhisperModel] = None
_active_device: str = settings.WHISPER_DEVICE
_active_compute_type: str = settings.WHISPER_COMPUTE_TYPE


class WhisperSttError(Exception):
    """Structured error raised for invalid audio or faster-whisper failures."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _is_whisper_model_cached(model_size: str) -> bool:
    """Check whether faster-whisper weights are already cached locally or model is loaded."""
    if _whisper_model is not None:
        return True
    from pathlib import Path

    size_token = (model_size or "small").strip()
    candidate_dir = Path(size_token)
    if candidate_dir.is_dir():
        return True
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_cache.is_dir():
        for d in hf_cache.glob(f"models--*--*{size_token}*"):
            if (d / "snapshots").is_dir() and any((d / "snapshots").iterdir()):
                return True
    return False


def get_whisper_status() -> Dict[str, Any]:
    """Return local faster-whisper readiness without blocking startup."""
    cached = _is_whisper_model_cached(settings.WHISPER_MODEL_SIZE)
    return {
        "provider": "faster-whisper",
        "local": True,
        "model_size": settings.WHISPER_MODEL_SIZE,
        "device": _active_device,
        "compute_type": _active_compute_type,
        "loaded": _whisper_model is not None,
        "cached": cached,
        "ready": bool(_whisper_model is not None or cached),
        "auto_detect_supported": True,
        "max_audio_bytes": settings.WHISPER_MAX_AUDIO_BYTES,
        "max_duration_seconds": settings.WHISPER_MAX_DURATION_SECONDS,
        "supported_languages": list(WHISPER_LANGUAGE_CODES.keys()),
    }


def _load_whisper_model() -> WhisperModel:
    """Lazy-load WhisperModel with safe fallback to CPU int8 if CUDA DLLs are missing."""
    global _whisper_model, _active_device, _active_compute_type
    if _whisper_model is not None:
        return _whisper_model

    with _model_lock:
        if _whisper_model is not None:
            return _whisper_model

        requested_device = (settings.WHISPER_DEVICE or "cpu").strip().lower()
        requested_compute = (settings.WHISPER_COMPUTE_TYPE or "int8").strip().lower()

        if requested_device in ("cuda", "auto"):
            try:
                model = WhisperModel(
                    settings.WHISPER_MODEL_SIZE,
                    device="cuda",
                    compute_type="int8_float16" if requested_compute == "int8" else requested_compute,
                )
                _whisper_model = model
                _active_device = "cuda"
                _active_compute_type = (
                    "int8_float16" if requested_compute == "int8" else requested_compute
                )
                return _whisper_model
            except Exception:
                # Fall back cleanly to CPU int8 on Windows if cuDNN/cuBLAS DLLs are absent
                pass

        model = WhisperModel(
            settings.WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )
        _whisper_model = model
        _active_device = "cpu"
        _active_compute_type = "int8"
        return _whisper_model


def decode_and_validate_audio(audio_bytes: bytes) -> Dict[str, Any]:
    """Validate audio payload size, decode via PyAV to 16kHz mono float32, and check duration/silence."""
    if not audio_bytes:
        raise WhisperSttError("EMPTY_AUDIO", "No audio data was received.")

    if len(audio_bytes) > settings.WHISPER_MAX_AUDIO_BYTES:
        max_mb = round(settings.WHISPER_MAX_AUDIO_BYTES / (1024 * 1024), 1)
        raise WhisperSttError(
            "AUDIO_TOO_LARGE",
            f"Audio recording exceeds the maximum allowed size of {max_mb} MB.",
        )

    try:
        container = av.open(io.BytesIO(audio_bytes))
    except Exception as exc:
        raise WhisperSttError(
            "INVALID_AUDIO_FORMAT",
            "Unsupported or corrupted audio payload. Expected WebM, WAV, OGG, or MP3.",
        ) from exc

    try:
        if not container.streams.audio:
            raise WhisperSttError(
                "INVALID_AUDIO_FORMAT", "No audio stream found inside the uploaded file."
            )

        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    except WhisperSttError:
        raise
    except Exception as exc:
        raise WhisperSttError(
            "AUDIO_DECODE_ERROR",
            f"Failed to decode audio frames ({exc.__class__.__name__}).",
        ) from exc
    finally:
        container.close()

    if not chunks:
        raise WhisperSttError("EMPTY_AUDIO", "Decoded audio contained no samples.")

    pcm = np.concatenate(chunks)
    audio_np = pcm.astype(np.float32) / 32768.0
    duration_seconds = float(len(audio_np) / 16000.0)

    if duration_seconds < settings.WHISPER_MIN_DURATION_SECONDS:
        raise WhisperSttError(
            "AUDIO_TOO_SHORT",
            "Recording was too short. Please speak for at least half a second.",
        )

    if duration_seconds > settings.WHISPER_MAX_DURATION_SECONDS:
        raise WhisperSttError(
            "AUDIO_TOO_LONG",
            f"Recording exceeds maximum duration of {int(settings.WHISPER_MAX_DURATION_SECONDS)} seconds.",
        )

    rms = float(np.sqrt(np.mean(np.square(audio_np))))
    if rms < MIN_AUDIO_RMS:
        raise WhisperSttError(
            "EMPTY_SPEECH",
            "Only silence was detected. Please speak closer to your microphone.",
        )

    return {
        "audio_np": audio_np,
        "duration_seconds": round(duration_seconds, 2),
        "rms": rms,
    }


def _run_whisper_sync(audio_np: np.ndarray, lang_code: Optional[str]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model = _load_whisper_model()
    transcribe_kwargs: Dict[str, Any] = {
        "language": lang_code,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 400},
        "beam_size": 5,
    }
    if lang_code == "en":
        transcribe_kwargs["initial_prompt"] = DOMAIN_INITIAL_PROMPT

    segments, info = model.transcribe(audio_np, **transcribe_kwargs)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    elapsed_s = time.perf_counter() - t0
    return {
        "text": text,
        "detected_language": getattr(info, "language", lang_code or "en"),
        "language_probability": round(
            float(getattr(info, "language_probability", 1.0) or 0.0), 3
        ),
        "processing_seconds": round(elapsed_s, 2),
        "stt_ms": round(elapsed_s * 1000.0, 1),
    }


def _decode_and_transcribe_sync(
    audio_bytes: bytes, lang_code: Optional[str]
) -> Dict[str, Any]:
    decoded = decode_and_validate_audio(audio_bytes)
    stt_res = _run_whisper_sync(decoded["audio_np"], lang_code)
    return {
        **stt_res,
        "duration_seconds": decoded["duration_seconds"],
    }


async def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    language: str = "English",
    fallback_language: str = "English",
) -> Dict[str, Any]:
    """Validate, decode, and transcribe browser microphone audio locally with faster-whisper."""
    try:
        validated_lang = validate_language(language, allow_auto=True)
    except Exception as exc:
        raise WhisperSttError("UNSUPPORTED_LANGUAGE", str(exc)) from exc

    lang_code = None if validated_lang == "Auto" else WHISPER_LANGUAGE_CODES[validated_lang]

    try:
        result = await asyncio.to_thread(
            _decode_and_transcribe_sync, audio_bytes, lang_code
        )
    except WhisperSttError:
        raise
    except Exception as exc:
        raise WhisperSttError(
            "TRANSCRIPTION_FAILED",
            f"Local Whisper transcription failed ({exc.__class__.__name__}).",
        ) from exc

    if not result["text"]:
        raise WhisperSttError(
            "EMPTY_SPEECH",
            "Could not recognize clear speech from the recording (background noise or silence).",
        )

    effective_lang = resolve_effective_language(
        validated_lang,
        text_sample=result["text"],
        detected_code=result["detected_language"],
        fallback_language=fallback_language,
    )

    return {
        "text": result["text"],
        "language": effective_lang,
        "requested_language": validated_lang,
        "detected_language": result["detected_language"],
        "language_probability": result["language_probability"],
        "duration_seconds": result["duration_seconds"],
        "processing_seconds": result["processing_seconds"],
        "stt_ms": result["stt_ms"],
    }
