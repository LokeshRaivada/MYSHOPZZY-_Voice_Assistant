"""Subtle procedural office background ambience generator and audio mixer for agent voice output."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from app.core.config import settings

AMBIENCE_ASSET_PATH = Path(__file__).resolve().parents[1] / "assets" / "office_ambience.wav"
AMBIENCE_DURATION_SECONDS = 45.0
AMBIENCE_SAMPLE_RATE = 22050
AMBIENCE_CROSSFADE_SECONDS = 3.0
# Reference active speech RMS matching Sarvam Bulbul v4-flash Kavitha voice output (~0.13).
# Playing the normalized ambience asset at 10**(AMBIENCE_VOLUME_DB / 20) places ambience ~20 dB below Kavitha.
AMBIENCE_REFERENCE_RMS = 0.13

AMBIENCE_SOURCE = (
    "Original procedural acoustic synthesis generated in-house by "
    "backend/app/services/ambience_service.py (zero third-party recordings)"
)
AMBIENCE_LICENSE = (
    "CC0 1.0 Universal (Public Domain / Royalty-Free, commercial use permitted, no attribution required)"
)


def _one_pole_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    """Fast vectorized IIR/FFT low-pass shaping without scipy dependency."""
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    spec = np.fft.rfft(x)
    # Smooth 2nd-order Butterworth-like rolloff
    ratio = freqs / max(1.0, cutoff_hz)
    gain = 1.0 / np.sqrt(1.0 + np.power(ratio, 4))
    return np.fft.irfft(spec * gain, n=len(x))


def _bandpass_fft(x: np.ndarray, low_hz: float, high_hz: float, sr: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    spec = np.fft.rfft(x)
    hp = np.where(freqs > 1.0, 1.0 / np.sqrt(1.0 + np.power(low_hz / np.maximum(freqs, 1.0), 4)), 0.0)
    lp = 1.0 / np.sqrt(1.0 + np.power(freqs / max(1.0, high_hz), 4))
    return np.fft.irfft(spec * hp * lp, n=len(x))


def generate_office_ambience_wav(
    output_path: Optional[Path] = None,
    *,
    duration_seconds: float = AMBIENCE_DURATION_SECONDS,
    sample_rate: int = AMBIENCE_SAMPLE_RATE,
    crossfade_seconds: float = AMBIENCE_CROSSFADE_SECONDS,
    seed: int = 20261217,
) -> Path:
    """Generate a 45 s seamless crossfaded soft office ambience WAV (room tone + distant murmur + light keyboard)."""
    target_path = Path(output_path) if output_path else AMBIENCE_ASSET_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    sr = int(sample_rate)
    out_samples = int(round(duration_seconds * sr))
    fade_samples = int(round(crossfade_seconds * sr))
    total_raw = out_samples + fade_samples
    t = np.arange(total_raw, dtype=np.float64) / sr

    # 1. Warm indoor room tone / HVAC airflow bed (gentle pink/low-pass < 320 Hz, zero harsh hiss)
    white_room = rng.normal(0.0, 1.0, total_raw)
    room_low = _one_pole_lowpass(white_room, 280.0, sr)
    room_low = room_low / (np.std(room_low) + 1e-9)
    # Very gentle sub-air warmth around 110 Hz
    room_warm = _bandpass_fft(rng.normal(0.0, 1.0, total_raw), 55.0, 190.0, sr)
    room_warm = room_warm / (np.std(room_warm) + 1e-9)
    room_bed = 0.55 * room_low + 0.30 * room_warm

    # 2. Distant unintelligible office chatter murmur (formant-filtered noise with slow syllabic swells)
    murmur_bed = np.zeros(total_raw, dtype=np.float64)
    for idx_layer, (f_lo, f_hi, mod_hz, phase) in enumerate(
        [
            (240.0, 620.0, 0.35, 0.4),
            (320.0, 880.0, 0.22, 1.9),
            (280.0, 740.0, 0.48, 3.3),
        ]
    ):
        band = _bandpass_fft(rng.normal(0.0, 1.0, total_raw), f_lo, f_hi, sr)
        band = band / (np.std(band) + 1e-9)
        # Slow conversational phrase cadence + natural pauses between murmur bursts
        phrase_env = np.clip(
            0.45
            + 0.45 * np.sin(2.0 * math.pi * mod_hz * t + phase)
            + 0.30 * np.sin(2.0 * math.pi * (mod_hz * 0.43) * t + phase * 1.7),
            0.05,
            1.0,
        )
        syllable_env = 0.55 + 0.45 * np.sin(2.0 * math.pi * (2.6 + 0.7 * idx_layer) * t + phase)
        murmur_bed += band * phrase_env * syllable_env
    murmur_bed = murmur_bed / (np.std(murmur_bed) + 1e-9)

    # 3. Light distant laptop/desk keyboard bursts (soft damped key taps, sparse and non-intrusive)
    keyboard_track = np.zeros(total_raw, dtype=np.float64)
    cursor_s = 1.4
    while cursor_s < (total_raw / sr) - 1.5:
        burst_keys = int(rng.integers(3, 9))
        for k_idx in range(burst_keys):
            tap_t = cursor_s + k_idx * float(rng.uniform(0.11, 0.24))
            tap_idx = int(tap_t * sr)
            tap_len = int(0.022 * sr)
            if tap_idx + tap_len >= total_raw:
                break
            local_t = np.arange(tap_len, dtype=np.float64) / sr
            amp = float(rng.uniform(0.18, 0.42))
            decay = np.exp(-local_t / 0.0055)
            tone_f1 = float(rng.uniform(620.0, 1150.0))
            tone_f2 = float(rng.uniform(1350.0, 2200.0))
            tap_noise = rng.normal(0.0, 0.35, tap_len)
            tap_sig = amp * decay * (
                0.55 * np.sin(2.0 * math.pi * tone_f1 * local_t)
                + 0.30 * np.sin(2.0 * math.pi * tone_f2 * local_t)
                + tap_noise
            )
            keyboard_track[tap_idx : tap_idx + tap_len] += tap_sig
        cursor_s += float(rng.uniform(2.6, 5.8))
    keyboard_track = _bandpass_fft(keyboard_track, 450.0, 2600.0, sr)
    kb_std = float(np.std(keyboard_track))
    if kb_std > 1e-9:
        keyboard_track = np.tanh((keyboard_track / kb_std) * 0.45)

    # Combine layers cleanly: warm room tone dominant, distant murmur soft, keyboard very light
    combined = 0.62 * room_bed + 0.32 * murmur_bed + 0.12 * keyboard_track
    combined = _one_pole_lowpass(combined, 3200.0, sr)

    # Equal-power crossfade tail [out_samples : out_samples + fade_samples] into head [0 : fade_samples]
    loop_buf = combined[:out_samples].copy()
    if fade_samples > 0:
        theta = np.linspace(0.0, 0.5 * math.pi, fade_samples, endpoint=False)
        fade_in = np.sin(theta)
        fade_out = np.cos(theta)
        tail_slice = combined[out_samples : out_samples + fade_samples]
        loop_buf[:fade_samples] = loop_buf[:fade_samples] * fade_in + tail_slice * fade_out

    # Soft-limit extreme crests without altering overall RMS, then normalize strictly to AMBIENCE_REFERENCE_RMS
    loop_buf = loop_buf - float(np.mean(loop_buf))
    rms = float(np.sqrt(np.mean(np.square(loop_buf))))
    if rms > 1e-9:
        loop_buf = loop_buf * (AMBIENCE_REFERENCE_RMS / rms)
    loop_buf = np.tanh(loop_buf / 0.85) * 0.85
    rms2 = float(np.sqrt(np.mean(np.square(loop_buf))))
    if rms2 > 1e-9:
        loop_buf = loop_buf * (AMBIENCE_REFERENCE_RMS / rms2)

    pcm16 = np.clip(np.round(loop_buf * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(target_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return target_path


def ensure_office_ambience_wav() -> Path:
    """Return path to office_ambience.wav, generating it once if missing."""
    if AMBIENCE_ASSET_PATH.is_file() and AMBIENCE_ASSET_PATH.stat().st_size > 1024:
        return AMBIENCE_ASSET_PATH
    return generate_office_ambience_wav(AMBIENCE_ASSET_PATH)


def _read_wav_pcm16_mono(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples / 32768.0, sr


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(x) == 0:
        return x
    new_len = max(1, int(round(len(x) * (dst_sr / float(src_sr)))))
    src_idx = np.linspace(0.0, len(x) - 1, new_len, endpoint=True)
    return np.interp(src_idx, np.arange(len(x), dtype=np.float64), x)


def measure_active_speech_rms(samples: np.ndarray, threshold: float = 0.01) -> float:
    """Measure RMS of active vocal frames so silence gaps don't under-estimate Kavitha's voice level."""
    if len(samples) == 0:
        return AMBIENCE_REFERENCE_RMS
    active = samples[np.abs(samples) >= threshold]
    if len(active) < max(32, len(samples) // 40):
        rms = float(np.sqrt(np.mean(np.square(samples))))
        return rms if rms > 1e-6 else AMBIENCE_REFERENCE_RMS
    return float(np.sqrt(np.mean(np.square(active))))


def mix_office_ambience_into_wav(
    speech_wav_bytes: bytes,
    *,
    enabled: Optional[bool] = None,
    volume_db: Optional[float] = None,
    loop_offset_samples: int = 0,
) -> bytes:
    """Mix seamless office ambience at `volume_db` (default -20 dB) below Kavitha's active speech RMS."""
    is_on = bool(settings.AMBIENCE_ENABLED) if enabled is None else bool(enabled)
    if not is_on or not speech_wav_bytes:
        return speech_wav_bytes

    db = float(settings.AMBIENCE_VOLUME_DB if volume_db is None else volume_db)
    db = max(-40.0, min(-18.0, db))

    speech, speech_sr = _read_wav_pcm16_mono(speech_wav_bytes)
    if len(speech) == 0:
        return speech_wav_bytes

    amb_path = ensure_office_ambience_wav()
    amb_samples, amb_sr = _read_wav_pcm16_mono(amb_path.read_bytes())
    if amb_sr != speech_sr:
        amb_samples = _resample_linear(amb_samples, amb_sr, speech_sr)

    if len(amb_samples) == 0:
        return speech_wav_bytes

    n = len(speech)
    offset = int(loop_offset_samples) % len(amb_samples)
    idx = (np.arange(n, dtype=np.int64) + offset) % len(amb_samples)
    amb_slice = amb_samples[idx]

    speech_rms = measure_active_speech_rms(speech)
    amb_rms = float(np.sqrt(np.mean(np.square(amb_slice)))) or AMBIENCE_REFERENCE_RMS
    target_amb_rms = speech_rms * (10.0 ** (db / 20.0))
    scale = target_amb_rms / max(1e-9, amb_rms)

    mixed = speech + (amb_slice * scale)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.96:
        mixed = mixed * (0.96 / peak)

    pcm16 = np.clip(np.round(mixed * 32767.0), -32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(speech_sr)
        wf.writeframes(pcm16.tobytes())
    return out.getvalue()


def get_ambience_config() -> Dict[str, Any]:
    """Return runtime ambience configuration and licensing metadata."""
    return {
        "enabled": bool(getattr(settings, "AMBIENCE_ENABLED", True)),
        "volume_db": float(getattr(settings, "AMBIENCE_VOLUME_DB", -20.0)),
        "url": "/api/v1/voice/ambience.wav",
        "duration_seconds": AMBIENCE_DURATION_SECONDS,
        "reference_rms": AMBIENCE_REFERENCE_RMS,
        "source": AMBIENCE_SOURCE,
        "license": AMBIENCE_LICENSE,
    }
