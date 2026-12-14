"""Server-side Speech-to-Text for live telephone audio powered by Sarvam AI Saaras v4."""

from typing import Optional

from app.core.config import settings
from app.services.sarvam_stt_service import (
    SarvamSttError,
    SarvamStreamingSttSession,
    collect_contextual_keyterms,
    transcribe_sarvam_pcm,
)
from app.services.telephony.call_audio_service import pcm_rms_energy

MIN_SPEECH_DURATION_MS = 350
MIN_SPEECH_RMS = 220.0


class SpeechToTextError(Exception):
    """Raised when server-side speech transcription fails."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


async def transcribe_telephone_pcm(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 8000,
    language: str = "Auto",
) -> Optional[str]:
    """Transcribe raw 16-bit mono PCM speech into text via Sarvam AI Saaras v4."""
    bytes_per_ms = (sample_rate * 2) / 1000.0
    if not pcm_bytes or (len(pcm_bytes) / bytes_per_ms) < MIN_SPEECH_DURATION_MS:
        return None
    if pcm_rms_energy(pcm_bytes) < MIN_SPEECH_RMS:
        return None

    try:
        return await transcribe_sarvam_pcm(
            pcm_bytes,
            sample_rate=sample_rate,
            language=language,
        )
    except SarvamSttError as exc:
        raise SpeechToTextError(exc.code, exc.message) from exc


def create_telephone_stt_stream(
    *,
    sample_rate: int = 8000,
    language: str = "Auto",
    db=None,
) -> Optional[SarvamStreamingSttSession]:
    """Create a Sarvam Saaras v4 streaming PCM STT session for low-latency live calling."""
    if not (settings.SARVAM_API_KEY or "").strip():
        return None
    terms = collect_contextual_keyterms(db)
    return SarvamStreamingSttSession(
        language=language,
        keyterms=terms,
        sample_rate=sample_rate,
        input_audio_codec="pcm_s16le",
        high_vad_sensitivity=True,
    )
