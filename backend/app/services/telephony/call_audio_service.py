"""Telephone audio decoding, resampling, VAD, WAV wrapping, and Exotel PCM chunking."""

import base64
import io
import math
import wave
from typing import Any, Dict, List

import miniaudio
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

EXOTEL_ALIGNMENT_BYTES = 320
EXOTEL_MIN_CHUNK_BYTES = 3200
EXOTEL_MAX_CHUNK_BYTES = 100000
DEFAULT_OUTGOING_CHUNK_BYTES = 6400  # 400ms at 8kHz 16-bit mono (multiple of 320)


def decode_base64_pcm(payload_b64: str) -> bytes:
    """Decode Base64-encoded PCM payload from Exotel media event."""
    if not payload_b64:
        return b""
    return base64.b64decode(payload_b64)


def encode_pcm_base64(pcm_bytes: bytes) -> str:
    """Encode raw Linear PCM bytes as Base64 string."""
    return base64.b64encode(pcm_bytes).decode("ascii")


def pcm_rms_energy(pcm_bytes: bytes) -> float:
    """Compute RMS energy of 16-bit little-endian signed mono PCM audio."""
    if len(pcm_bytes) < 2:
        return 0.0
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype="<i2").astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


_VOICE_BAND_SOS_CACHE: Dict[int, np.ndarray] = {}


def _get_voice_band_sos(sample_rate: int) -> np.ndarray:
    sr = max(4000, int(sample_rate))
    sos = _VOICE_BAND_SOS_CACHE.get(sr)
    if sos is None:
        nyq = sr * 0.5
        low = min(300.0, nyq * 0.3)
        high = min(3400.0, nyq * 0.85)
        sos = butter(2, [low, high], btype="bandpass", fs=sr, output="sos")
        _VOICE_BAND_SOS_CACHE[sr] = sos
    return sos


def analyze_pcm_speech_frame(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 8000,
    noise_floor_rms: float = 80.0,
    speech_min_rms: float = 240.0,
    barge_in_min_rms: float = 780.0,
) -> Dict[str, Any]:
    """Analyze an incoming PCM frame using 300-3400Hz band-pass energy + ZCR + adaptive noise floor."""
    if len(pcm_bytes) < 4:
        return {
            "raw_rms": 0.0,
            "voice_band_rms": 0.0,
            "zcr": 0.0,
            "is_speech": False,
            "is_barge_in": False,
            "cleaned_pcm": pcm_bytes,
        }
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    raw = np.frombuffer(pcm_bytes[:usable_len], dtype="<i2").astype(np.float64)
    raw_rms = float(np.sqrt(np.mean(np.square(raw)))) if raw.size else 0.0
    if raw.size < 8:
        return {
            "raw_rms": raw_rms,
            "voice_band_rms": raw_rms,
            "zcr": 0.0,
            "is_speech": raw_rms >= speech_min_rms,
            "is_barge_in": raw_rms >= barge_in_min_rms,
            "cleaned_pcm": pcm_bytes[:usable_len],
        }

    centered = raw - float(np.mean(raw))
    hpf = sosfilt(_get_highpass_sos(sample_rate, 85.0), centered)
    cleaned_pcm = np.clip(np.rint(hpf), -32768, 32767).astype("<i2").tobytes()

    band = sosfilt(_get_voice_band_sos(sample_rate), centered)
    voice_band_rms = float(np.sqrt(np.mean(np.square(band))))

    signs = np.signbit(band)
    zcr = float(np.mean(signs[1:] != signs[:-1])) if band.size > 1 else 0.0
    # Valid human vocal band zero-crossing rate at 8kHz (~0.02..0.68); rejects DC, 60Hz hum, and sharp clicks
    zcr_valid = 0.02 <= zcr <= 0.68
    vocal_ratio = voice_band_rms / max(raw_rms, 1.0)

    adaptive_speech_gate = max(speech_min_rms, noise_floor_rms * 2.15)
    adaptive_barge_gate = max(barge_in_min_rms, noise_floor_rms * 3.6)

    is_speech = (voice_band_rms >= adaptive_speech_gate and zcr_valid) or (raw_rms >= speech_min_rms * 1.4 and zcr_valid and vocal_ratio >= 0.35)
    is_barge_in = (
        vocal_ratio >= 0.42
        and zcr_valid
        and (
            voice_band_rms >= adaptive_barge_gate
            or raw_rms >= barge_in_min_rms * 1.25
        )
    )
    return {
        "raw_rms": round(raw_rms, 2),
        "voice_band_rms": round(voice_band_rms, 2),
        "vocal_ratio": round(vocal_ratio, 3),
        "zcr": round(zcr, 4),
        "is_speech": bool(is_speech),
        "is_barge_in": bool(is_barge_in),
        "cleaned_pcm": cleaned_pcm,
    }


_HPF_SOS_CACHE: Dict[tuple[int, float], np.ndarray] = {}


def _get_highpass_sos(sample_rate: int, highpass_hz: float) -> np.ndarray:
    nyquist = sample_rate * 0.5
    norm_cutoff = max(20.0, min(float(highpass_hz), nyquist * 0.45))
    key = (int(sample_rate), round(norm_cutoff, 1))
    sos = _HPF_SOS_CACHE.get(key)
    if sos is None:
        sos = butter(2, norm_cutoff, btype="highpass", fs=sample_rate, output="sos")
        _HPF_SOS_CACHE[key] = sos
    return sos


def preprocess_pcm_speech(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 8000,
    highpass_hz: float = 85.0,
) -> bytes:
    """Remove DC bias and sub-speech hum/rumble (<85 Hz) without distorting vocal formants."""
    if len(pcm_bytes) < 4 or sample_rate < 400:
        return pcm_bytes
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_len < 4:
        return pcm_bytes
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype="<i2").astype(np.float64)
    if samples.size < 8:
        return pcm_bytes
    # Remove DC offset cleanly, then attenuate sub-85Hz rumble/AC hum using 2nd-order Butterworth HPF
    centered = samples - float(np.mean(samples))
    sos = _get_highpass_sos(sample_rate, highpass_hz)
    filtered = sosfilt(sos, centered)
    pcm_int16 = np.clip(np.rint(filtered), -32768, 32767).astype("<i2")
    return pcm_int16.tobytes()


def pcm_noise_reduction_metrics(
    raw_pcm: bytes,
    filtered_pcm: bytes,
    *,
    sample_rate: int = 8000,
) -> Dict[str, float]:
    """Measure DC offset removal, sub-90Hz noise attenuation, and speech-band preservation."""
    usable = min(len(raw_pcm), len(filtered_pcm))
    usable -= usable % 2
    if usable < 16:
        return {"raw_dc": 0.0, "filtered_dc": 0.0, "low_band_attenuation_db": 0.0, "speech_band_delta_db": 0.0}
    raw_s = np.frombuffer(raw_pcm[:usable], dtype="<i2").astype(np.float64)
    flt_s = np.frombuffer(filtered_pcm[:usable], dtype="<i2").astype(np.float64)
    freqs = np.fft.rfftfreq(usable // 2, d=1.0 / sample_rate)
    raw_mag = np.abs(np.fft.rfft(raw_s)) ** 2
    flt_mag = np.abs(np.fft.rfft(flt_s)) ** 2
    low_mask = (freqs > 0.0) & (freqs <= 85.0)
    speech_mask = (freqs >= 250.0) & (freqs <= min(3600.0, sample_rate * 0.45))
    raw_low = float(np.sum(raw_mag[low_mask])) + 1e-12
    flt_low = float(np.sum(flt_mag[low_mask])) + 1e-12
    raw_sp = float(np.sum(raw_mag[speech_mask])) + 1e-12
    flt_sp = float(np.sum(flt_mag[speech_mask])) + 1e-12
    return {
        "raw_dc": round(abs(float(np.mean(raw_s))), 2),
        "filtered_dc": round(abs(float(np.mean(flt_s))), 2),
        "low_band_attenuation_db": round(10.0 * math.log10(raw_low / flt_low), 2),
        "speech_band_delta_db": round(10.0 * math.log10(flt_sp / raw_sp), 2),
    }


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 8000, *, denoise: bool = True) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into an in-memory RIFF WAV file."""
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    payload = pcm_bytes[:usable_len]
    if denoise and len(payload) >= 16:
        payload = preprocess_pcm_speech(payload, sample_rate=sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(payload)
    return buf.getvalue()


def mp3_to_exotel_pcm(mp3_bytes: bytes, target_sample_rate: int = 8000) -> bytes:
    """Decode MP3 TTS output and resample to 16-bit signed LE mono PCM for Exotel."""
    if not mp3_bytes:
        return b""

    decoded = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
    )
    samples = np.array(decoded.samples, dtype=np.float64)
    src_rate = int(decoded.sample_rate)

    if samples.size == 0:
        return b""

    if src_rate != target_sample_rate:
        divisor = math.gcd(target_sample_rate, src_rate)
        up = target_sample_rate // divisor
        down = src_rate // divisor
        samples = resample_poly(samples, up, down)

    pcm_int16 = np.clip(np.rint(samples), -32768, 32767).astype("<i2")
    return pcm_int16.tobytes()


def chunk_pcm_for_exotel(
    pcm_bytes: bytes, chunk_size: int = DEFAULT_OUTGOING_CHUNK_BYTES
) -> List[bytes]:
    """Split PCM audio into Exotel-compliant chunks.

    Exotel Voicebot Applet requires:
    - Chunk size >= 3,200 bytes and <= 100,000 bytes
    - Every chunk strictly a multiple of 320 bytes
    """
    if not pcm_bytes:
        return []

    aligned_size = max(
        EXOTEL_MIN_CHUNK_BYTES,
        min(
            EXOTEL_MAX_CHUNK_BYTES,
            (chunk_size // EXOTEL_ALIGNMENT_BYTES) * EXOTEL_ALIGNMENT_BYTES,
        ),
    )

    chunks: List[bytes] = []
    for offset in range(0, len(pcm_bytes), aligned_size):
        piece = pcm_bytes[offset : offset + aligned_size]
        # Pad tail piece with zero-silence so it meets Exotel's 320-byte alignment and 3.2KB min
        min_required = EXOTEL_MIN_CHUNK_BYTES if len(piece) < EXOTEL_MIN_CHUNK_BYTES else len(piece)
        remainder = min_required % EXOTEL_ALIGNMENT_BYTES
        target_len = (
            min_required
            if remainder == 0
            else min_required + (EXOTEL_ALIGNMENT_BYTES - remainder)
        )
        if len(piece) < target_len:
            piece = piece + (b"\x00" * (target_len - len(piece)))
        chunks.append(piece)

    return chunks
