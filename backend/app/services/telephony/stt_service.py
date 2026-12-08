"""Server-side Speech-to-Text abstraction for live telephone audio (no browser APIs)."""

import base64
from typing import Optional

import httpx

from app.core.config import settings
from app.services.telephony.call_audio_service import pcm_rms_energy, pcm_to_wav_bytes
from app.services.voice_orchestrator import SUPPORTED_LANGUAGES, validate_language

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
    language: str = "English",
) -> Optional[str]:
    """Transcribe raw 16-bit mono PCM speech into text via Deepgram, Groq Whisper, or Gemini."""
    validated_lang = validate_language(language)
    bcp47 = SUPPORTED_LANGUAGES[validated_lang]["bcp47"]

    bytes_per_ms = (sample_rate * 2) / 1000.0
    if not pcm_bytes or (len(pcm_bytes) / bytes_per_ms) < MIN_SPEECH_DURATION_MS:
        return None

    if pcm_rms_energy(pcm_bytes) < MIN_SPEECH_RMS:
        return None

    wav_bytes = pcm_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)

    # 1. Optional Deepgram Nova-2 REST STT
    if settings.DEEPGRAM_API_KEY:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                res = await client.post(
                    "https://api.deepgram.com/v1/listen",
                    params={
                        "model": "nova-2",
                        "language": bcp47,
                        "smart_format": "true",
                    },
                    headers={
                        "Authorization": f"Token {settings.DEEPGRAM_API_KEY}",
                        "Content-Type": "audio/wav",
                    },
                    content=wav_bytes,
                )
                res.raise_for_status()
                transcript = (
                    res.json()
                    .get("results", {})
                    .get("channels", [{}])[0]
                    .get("alternatives", [{}])[0]
                    .get("transcript", "")
                    .strip()
                )
                return transcript or None
        except Exception as exc:
            raise SpeechToTextError(
                "STT_DEEPGRAM_ERROR", f"Deepgram STT failed ({exc.__class__.__name__})."
            ) from exc

    # 2. Optional Groq Whisper STT
    if settings.GROQ_API_KEY:
        lang_iso = bcp47.split("-")[0]
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                res = await client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
                    data={"model": "whisper-large-v3-turbo", "language": lang_iso},
                    files={"file": ("caller.wav", wav_bytes, "audio/wav")},
                )
                res.raise_for_status()
                return (res.json().get("text") or "").strip() or None
        except Exception as exc:
            raise SpeechToTextError(
                "STT_GROQ_ERROR", f"Groq Whisper STT failed ({exc.__class__.__name__})."
            ) from exc

    # 3. Google Gemini 2.5 Flash Multimodal Audio STT (uses existing GEMINI_API_KEY)
    if settings.GEMINI_API_KEY:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.GEMINI_MODEL or 'gemini-2.5-flash'}:generateContent"
        )
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        prompt = (
            f"Transcribe the caller's spoken words verbatim in {validated_lang} ({bcp47}). "
            "Output ONLY the transcribed text. If there is only silence or unintelligible noise, "
            "output exactly EMPTY."
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": "audio/wav", "data": audio_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 256,
                **(
                    {"thinkingConfig": {"thinkingBudget": 0}}
                    if "2.5" in (settings.GEMINI_MODEL or "")
                    else {}
                ),
            },
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                res = await client.post(
                    endpoint,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": settings.GEMINI_API_KEY,
                    },
                    json=payload,
                )
                res.raise_for_status()
                candidates = res.json().get("candidates") or []
                parts = candidates[0].get("content", {}).get("parts") or [] if candidates else []
                text = " ".join(p.get("text", "") for p in parts if p.get("text")).strip()
                if not text or text.upper() == "EMPTY":
                    return None
                return text
        except Exception as exc:
            raise SpeechToTextError(
                "STT_GEMINI_ERROR", f"Gemini audio transcription failed ({exc.__class__.__name__})."
            ) from exc

    raise SpeechToTextError(
        "STT_NOT_CONFIGURED",
        "No server-side STT credential configured (set GEMINI_API_KEY, DEEPGRAM_API_KEY, or GROQ_API_KEY).",
    )
