"""Telephone audio decoding, resampling, VAD, WAV wrapping, and Exotel PCM chunking."""

import base64
import io
import math
import wave
from typing import List

import miniaudio
import numpy as np
from scipy.signal import resample_poly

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


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 8000) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into an in-memory RIFF WAV file."""
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes[:usable_len])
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
