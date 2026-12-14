"""Sarvam AI Bulbul v4 Flash Text-to-Speech service supporting REST & low-latency streaming audio."""

import asyncio
import base64
from dataclasses import dataclass
import logging
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from sarvamai import AsyncSarvamAI
from sqlalchemy.orm import Session

from app.core.config import refresh_sarvam_api_key_from_env, settings
from app.services.voice_orchestrator import SUPPORTED_LANGUAGES, validate_language

logger = logging.getLogger("heits.sarvam_tts")
_SARVAM_TTS_CLIENTS: Dict[Tuple[int, str, int, float], AsyncSarvamAI] = {}
_PREGENERATED_GREETING_CACHE: Dict[Tuple[str, str, str, float], List[bytes]] = {}

SUPPORTED_SARVAM_MODELS: Tuple[str, ...] = ("bulbul:v4-flash", "bulbul:v3")


@dataclass(frozen=True)
class UnifiedVoiceConfig:
    """Single canonical TTS voice settings shared across greeting, live stream, fallback, and REST."""

    model: str
    speaker: str
    pace: float
    temperature: float
    pitch: float
    sample_rate: int = 22050

_MARKDOWN_EDGE_UNDERSCORE_RE = re.compile(r"(?<!\w)_|_(?!\w)")
_MARKDOWN_STRIP_RE = re.compile(r"(\*\*|__|\*|`|#+)")
_CITATION_STRIP_RE = re.compile(r"\s*\[[^\[\]]+?\s*·\s*#\d+\]")


def _int_to_words(num: int) -> str:
    """Convert non-negative integers (0..999999) into natural spoken English words."""
    if num < 0:
        return _int_to_words(abs(num))
    ones = (
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    )
    tens = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
    if num < 20:
        return ones[num]
    if num < 100:
        q, r = divmod(num, 10)
        return f"{tens[q]} {ones[r]}" if r else tens[q]
    if num < 1000:
        q, r = divmod(num, 100)
        return f"{ones[q]} hundred { _int_to_words(r) }".replace("  ", " ") if r else f"{ones[q]} hundred"
    if num < 1000000:
        q, r = divmod(num, 1000)
        return f"{_int_to_words(q)} thousand {_int_to_words(r)}" if r else f"{_int_to_words(q)} thousand"
    return " ".join(ones[int(d)] for d in str(num))


def prepare_for_speech(
    text: str,
    *,
    language: str = "English",
    for_tts: bool = True,
    convert_all_digits: bool = False,
) -> str:
    """Normalize prices, abbreviations, brand names, markdown, and natural pauses for spoken voice & TTS."""
    clean = (text or "").strip()
    if not clean:
        return ""

    clean = _CITATION_STRIP_RE.sub("", clean)
    clean = _MARKDOWN_STRIP_RE.sub("", clean)
    clean = _MARKDOWN_EDGE_UNDERSCORE_RE.sub("", clean)

    # Never speak banned phrases, software jargon, or mix 'sir'/'madam' with 'అండి' in one sentence
    clean = re.sub(r"నమస్కారం\s+అండి[!,.\s]*", "Hello sir, ", clean)
    clean = re.sub(r"\b(?:web(?:site)?\s+visitor|web\s+voice\s+visitor)\b", "customer", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*,?\s*మరియు\s+", ", ఇంకా ", clean)
    clean = re.sub(r"మై\s*షాప్\u200c?\s*జీ|మైషాప్\u200c?జీ", "MyShopzzy", clean)
    clean = re.sub(r"\b(?:classic|table)\s+views?\b", "order list", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bSKUs?\b", "products", clean, flags=re.IGNORECASE)
    if re.search(r"\b(?:sir|madam)\b", clean, flags=re.IGNORECASE) and "అండి" in clean:
        parts = []
        for s in re.split(r"(?<=[.!?।])\s+", clean):
            if re.search(r"\b(?:sir|madam)\b", s, flags=re.IGNORECASE) and "అండి" in s:
                s = re.sub(r"(?:,?\s*అండి\b|అండి\s*,?)", "", s)
                s = re.sub(r"\s+([,.!?])", r"\1", s)
            parts.append(s)
        clean = " ".join(p.strip() for p in parts if p.strip())

    # Convert line breaks / bullet prefixes and heavy punctuation into natural breathing pauses
    clean = re.sub(r"\s*[\r\n]+\s*[-•*]?\s*", ", ", clean)
    clean = re.sub(
        r"(\d+(?:\s*(?:AM|PM))?)\s*[-–]\s*(\d+(?:\s*(?:AM|PM))?)",
        r"\1 to \2",
        clean,
        flags=re.IGNORECASE,
    )
    clean = clean.replace("&", " and ").replace(";", ",")
    clean = re.sub(r"\s*—\s*", ", ", clean)
    clean = re.sub(r"\s+[-–]\s+", ", ", clean)
    clean = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", clean)

    # Normalize MyShopzzy subscription prices and currency expressions across ALL languages (never leave 1,999 / 2,999 digits)
    conj_word = " and " if language == "English" else " "
    cap_prefix = language == "English"
    one_p = ("One" if cap_prefix else "one") + f" thousand nine hundred{conj_word}ninety-nine rupees"
    two_p = ("Two" if cap_prefix else "two") + f" thousand nine hundred{conj_word}ninety-nine rupees"
    nine_p = ("Nine" if cap_prefix else "nine") + f" thousand five hundred{conj_word}ninety-nine rupees"
    s167_p = ("One hundred and sixty-seven" if cap_prefix else "one sixty-seven") + " rupees"

    clean = re.sub(
        r"(?:₹|Rs\.?\s*)?1,?999\s*(?:/\s*(?:yr|year)|per\s+year|annually)\b",
        f"{one_p} per year",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"(?:₹|Rs\.?\s*)?1,?999(?:\s*(?:rupees?|రూపాయలు|रुपये))?\b",
        one_p,
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"(?:₹|Rs\.?\s*)?2,?999\s*(?:/\s*(?:yr|year)|per\s+year|annually)\b",
        f"{two_p} per year",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"(?:₹|Rs\.?\s*)?2,?999(?:\s*(?:rupees?|రూపాయలు|रुपये))?\b",
        two_p,
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"(?:₹|Rs\.?\s*)?9,?599\s*(?:/\s*(?:yr|year)|per\s+year|annually)\b",
        f"{nine_p} per year",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"(?:₹|Rs\.?\s*)?9,?599(?:\s*(?:rupees?|రూపాయలు|रुपये))?\b",
        nine_p,
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"(?:₹|Rs\.?\s*)?167(?:\s*(?:rupees?|రూపాయలు|रुपये|/\s*(?:mo|month)))?\b",
        s167_p,
        clean,
        flags=re.IGNORECASE,
    )
    if language == "English":
        clean = re.sub(r"₹\s*(\d[\d,]*)", r"\1 rupees", clean)
        clean = re.sub(r"\bRs\.?\s*(\d[\d,]*)", r"\1 rupees", clean, flags=re.IGNORECASE)
    elif language == "Telugu":
        clean = re.sub(r"(?:₹|Rs\.?\s*)(\d[\d,]*)", r"\1 రూపాయలు", clean, flags=re.IGNORECASE)
    else:
        clean = re.sub(r"(?:₹|Rs\.?\s*)(\d[\d,]*)", r"\1 रुपये", clean, flags=re.IGNORECASE)

    clean = re.sub(r"\s*/\s*(?:yr|year)\b", " per year", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*/\s*(?:mo|month)\b", " per month", clean, flags=re.IGNORECASE)

    if convert_all_digits:
        clean = clean.replace("₹", " rupees ")
        clean = re.sub(r"\b(\d+)\s*g\b", r"\1 grams", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\b(\d+)\s*kg\b", r"\1 kg", clean, flags=re.IGNORECASE)

        def _repl_time(m: re.Match) -> str:
            h = int(m.group(1))
            mins = int(m.group(2))
            h_w = _int_to_words(h)
            return h_w if mins == 0 else f"{h_w} {_int_to_words(mins)}"

        clean = re.sub(r"\b(\d{1,2}):(\d{2})\b", _repl_time, clean)

        def _repl_digits(m: re.Match) -> str:
            raw_num = m.group(0).replace(",", "")
            if len(raw_num) >= 8:
                return " ".join(_int_to_words(int(ch)) for ch in raw_num)
            try:
                return _int_to_words(int(raw_num))
            except ValueError:
                return raw_num

        clean = re.sub(r"\d+(?:,\d+)*", _repl_digits, clean)

    if for_tts:
        # Pronounce e-commerce & technical abbreviations cleanly for audio
        clean = re.sub(r"\bPOS\b", "P-O-S", clean)
        clean = re.sub(r"\bSKU\b", "S-K-U", clean)
        clean = re.sub(r"\bSEO\b", "S-E-O", clean)
        clean = re.sub(r"\bGST\b", "G-S-T", clean)
        clean = re.sub(r"\bUPI\b", "U-P-I", clean)
        clean = re.sub(r"\bCOD\b", "C-O-D", clean)
        clean = re.sub(r"\bCRM\b", "C-R-M", clean)
        clean = re.sub(r"\bMOQ\b", "M-O-Q", clean)
        clean = re.sub(r"\bFAQs\b", "F-A-Qs", clean)
        clean = re.sub(r"\bFAQ\b", "F-A-Q", clean)
        clean = re.sub(r"\bDMs\b", "D-M-s", clean)
        clean = re.sub(r"\bDM\b", "D-M", clean)
        clean = re.sub(r"\bAI\b", "A-I", clean)
        clean = re.sub(r"\bINR\b", "Indian Rupees", clean)
        clean = re.sub(r"\bUSD\b", "US Dollars", clean)

        # Company, shipping partner, and product terms
        clean = re.sub(r"\bShiprocket\b", "Ship-Rocket", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bShipmozo\b", "Ship-Mo-zo", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\be-commerce\b", "Ee-commerce", clean, flags=re.IGNORECASE)

        if language == "English":
            clean = re.sub(r"\bMyShopzzy\b", "My-Shop-zee", clean, flags=re.IGNORECASE)
        elif language == "Telugu":
            clean = re.sub(r"\bMyShopzzy\b", "మై షాప్ జీ", clean, flags=re.IGNORECASE)
        else:
            clean = re.sub(r"\bMyShopzzy\b", "माय शॉप ज़ी", clean, flags=re.IGNORECASE)

    # Tidy natural comma pauses without collapsing spacing
    clean = re.sub(r",\s*,+", ",", clean)
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ,")
    return clean


def _get_sarvam_tts_client(api_key: str) -> AsyncSarvamAI:
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    timeout = float(settings.SARVAM_TIMEOUT_SECONDS)
    key = (loop_id, api_key, id(AsyncSarvamAI), timeout)
    client = _SARVAM_TTS_CLIENTS.get(key)
    if client is not None:
        return client
    client = AsyncSarvamAI(api_subscription_key=api_key, timeout=timeout)
    if len(_SARVAM_TTS_CLIENTS) > 8:
        _SARVAM_TTS_CLIENTS.clear()
    _SARVAM_TTS_CLIENTS[key] = client
    return client

SARVAM_TTS_LANGUAGE_CODES: Dict[str, str] = {
    "English": "en-IN",
    "Telugu": "te-IN",
    "Hindi": "hi-IN",
}

SARVAM_VOICE_CATALOG: List[Dict[str, Any]] = [
    {
        "voice_id": "sunny_en_social",
        "name": "Sunny (English · Sales & Conversational Male)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "sunny_enhi_customer",
        "name": "Sunny (EN/HI · Warm Customer Engagement)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "shubh_enhi_companion",
        "name": "Shubh (Male · Conversational · Friendly)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "ojas_en_social",
        "name": "Ojas (English · Consultative Sales Male)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "manan_hi_conversational",
        "name": "Manan (Male · Conversational · Consistent)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "dev_en_conversational",
        "name": "Dev (English · Conversational Call Agent)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "deven_en_conversation",
        "name": "Deven (English · Warm Conversational)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "simran_en_sales",
        "name": "Simran (English · Female Sales Representative)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "simran_enhi_customer",
        "name": "Simran (EN/HI · Female Warm Customer Engagement)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "ishita_enhi_customer",
        "name": "Ishita (EN/HI · Female Customer Care)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "shalini_en_customer",
        "name": "Shalini (English · Female Consultative Support)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "simran_en_conversation",
        "name": "Simran (English · Conversational)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "ishita_en_customer",
        "name": "Ishita (English · Customer Support)",
        "language": "English",
        "locale": "en-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "tarun_te_narration",
        "name": "Tarun (Telugu · Verified Male Voice)",
        "language": "Telugu",
        "locale": "te-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "kavitha_te_conversation",
        "name": "Kavitha (Telugu · Conversational)",
        "language": "Telugu",
        "locale": "te-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "pooja_te_conversation",
        "name": "Pooja (Telugu · Conversational)",
        "language": "Telugu",
        "locale": "te-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "tarun_hi_sales",
        "name": "Tarun (Hindi · Consultative Sales Male)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "aditya_hi_sales",
        "name": "Aditya (Hindi · Sales Representative)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "shubh_hi_ecomm",
        "name": "Shubh (Hindi · E-Commerce Sales Male)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "aditya_hi_conversational",
        "name": "Aditya (Hindi · Conversational Call Agent)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "simran_hi_sales",
        "name": "Simran (Hindi · Female Sales Representative)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "ritu_hi_sales",
        "name": "Ritu (Hindi · Female Sales Representative)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "ritu_hi_customer_warm",
        "name": "Ritu (Hindi · Warm Customer Support)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
    {
        "voice_id": "kavya_hi_conversational",
        "name": "Kavya (Hindi · Conversational)",
        "language": "Hindi",
        "locale": "hi-IN",
        "sample_rate": 22050,
    },
]

_DEFAULT_SPEAKER_BY_LANG: Dict[str, str] = {
    "English": settings.SARVAM_TTS_SPEAKER_EN,
    "Telugu": settings.SARVAM_TTS_SPEAKER_TE,
    "Hindi": settings.SARVAM_TTS_SPEAKER_HI,
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?:[.!?।॥]+|\n+)(?=\s|$)")


@dataclass
class SarvamTtsResult:
    """Normalized audio payload synthesized by Sarvam Bulbul v4 Flash."""

    audio_bytes: bytes
    media_type: str
    provider: str
    voice_id: str
    sample_rate: int
    latency_ms: float


class SarvamTtsError(Exception):
    """Structured error raised when Sarvam TTS fails or is misconfigured."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def extract_ready_tts_segment(
    buffer: str,
    *,
    flush: bool = False,
    is_first_segment: bool = False,
) -> Tuple[str, str]:
    """Extract incremental sentence/clause from streamed LLM output for minimal first-audio latency."""
    if not buffer:
        return "", ""
    if flush:
        clean = buffer.strip()
        return clean, ""

    min_sentence_chars = 4 if is_first_segment else 14
    for match in _SENTENCE_SPLIT_RE.finditer(buffer):
        end_idx = match.end()
        candidate = buffer[:end_idx].strip()
        if len(candidate) >= min_sentence_chars or match.group(0).startswith(("\n", "!", "?", "।", "॥")):
            return candidate, buffer[end_idx:].lstrip()

    clause_trigger_len = 10 if is_first_segment else 72
    clause_min_split = 6 if is_first_segment else 32
    if len(buffer) >= clause_trigger_len:
        for idx in range(min(len(buffer) - 1, clause_trigger_len + 24), clause_min_split, -1):
            if buffer[idx] in {",", ";", ":"} and idx + 1 < len(buffer) and buffer[idx + 1].isspace():
                return buffer[: idx + 1].strip(), buffer[idx + 1 :].lstrip()

    if is_first_segment and len(buffer) >= 18:
        split_limit = min(len(buffer) - 1, 28)
        for idx in range(split_limit, 11, -1):
            if buffer[idx].isspace():
                candidate = buffer[:idx].strip()
                if len(candidate) >= 12:
                    return candidate, buffer[idx + 1 :].lstrip()

    return "", buffer


def resolve_sarvam_speaker(
    language: str,
    voice_id: Optional[str] = None,
    *,
    model: Optional[str] = None,
) -> str:
    """Resolve a valid Sarvam Bulbul speaker ID, keeping any valid session speaker locked across language changes."""
    clean_voice = (voice_id or "").strip()
    if clean_voice:
        if model == "bulbul:v3" and "_" not in clean_voice and clean_voice.isalpha():
            return clean_voice.lower()
        if any(v["voice_id"] == clean_voice for v in SARVAM_VOICE_CATALOG):
            return clean_voice
    return _DEFAULT_SPEAKER_BY_LANG.get(language, settings.SARVAM_TTS_SPEAKER_TE)


def get_unified_voice_config(
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    pace: Optional[float] = None,
    sample_rate: int = 22050,
) -> UnifiedVoiceConfig:
    """Return one single unified voice config (model, speaker, pace, temperature, pitch) for the call."""
    effective_model = model if model in SUPPORTED_SARVAM_MODELS else settings.SARVAM_TTS_MODEL
    speaker = resolve_sarvam_speaker(
        language,
        voice_id=voice_id or settings.SARVAM_TTS_SPEAKER_TE,
        model=effective_model,
    )
    raw_pace = float(settings.TELEPHONY_TTS_PACE) if pace is None else float(pace)
    effective_pace = round(max(0.7, min(1.4, raw_pace)), 2)
    return UnifiedVoiceConfig(
        model=effective_model,
        speaker=speaker,
        pace=effective_pace,
        temperature=float(settings.TELEPHONY_TTS_TEMPERATURE),
        pitch=float(settings.TELEPHONY_TTS_PITCH),
        sample_rate=int(sample_rate or 22050),
    )


def clear_pregenerated_greeting_cache() -> None:
    _PREGENERATED_GREETING_CACHE.clear()


async def _synth_wav_chunks_cached(
    text: str,
    *,
    validated: str,
    cfg: UnifiedVoiceConfig,
    use_ws_stream: bool = False,
) -> List[bytes]:
    from app.services.telephony.call_audio_service import pcm_to_wav_bytes

    clean = (text or "").strip()
    if not clean:
        return []
    cache_key = (clean, validated, cfg.speaker, cfg.pace)
    cached = _PREGENERATED_GREETING_CACHE.get(cache_key)
    if cached:
        return list(cached)

    pcm = b""
    if use_ws_stream:
        try:
            async def _single_seg():
                yield clean

            parts: List[bytes] = []
            async for chunk_b, _m, _s in stream_sarvam_tts_websocket(
                _single_seg(),
                language=validated,
                voice_id=cfg.speaker,
                model=cfg.model,
                sample_rate=cfg.sample_rate,
                output_audio_codec="linear16",
                pace=cfg.pace,
                temperature=cfg.temperature,
                pitch=cfg.pitch,
                min_buffer_size=10,
                max_chunk_length=120,
            ):
                if chunk_b:
                    parts.append(chunk_b)
            pcm = b"".join(parts)
        except Exception:
            pcm = b""

    if not pcm:
        res = await synthesize_sarvam_tts(
            clean,
            language=validated,
            voice_id=cfg.speaker,
            model=cfg.model,
            output_audio_codec="linear16",
            sample_rate=cfg.sample_rate,
            pace=cfg.pace,
            temperature=cfg.temperature,
            pitch=cfg.pitch,
        )
        pcm = res.audio_bytes

    usable = len(pcm) - (len(pcm) % 2)
    pcm = pcm[:usable]
    # Trim dead leading/trailing digital silence (>35ms) so cached reactions join naturally without dead gaps
    if len(pcm) > 4400:
        import array as _arr
        samples = _arr.array("h")
        samples.frombytes(pcm)
        thresh = 160
        start_i = 0
        n_samp = len(samples)
        while start_i < n_samp and abs(samples[start_i]) <= thresh:
            start_i += 1
        end_i = n_samp - 1
        while end_i > start_i and abs(samples[end_i]) <= thresh:
            end_i -= 1
        if end_i > start_i:
            pad_head = min(start_i, max(1, int(cfg.sample_rate * 0.025)))
            pad_tail = min((n_samp - 1) - end_i, max(1, int(cfg.sample_rate * 0.045)))
            trimmed = samples[max(0, start_i - pad_head) : min(n_samp, end_i + 1 + pad_tail)]
            if len(trimmed) >= 1600:
                pcm = trimmed.tobytes()
    step = 11026
    chunks = [
        pcm_to_wav_bytes(pcm[off : off + step], sample_rate=cfg.sample_rate)
        for off in range(0, len(pcm), step)
        if pcm[off : off + step]
    ]
    if chunks:
        if len(_PREGENERATED_GREETING_CACHE) > 200:
            _PREGENERATED_GREETING_CACHE.clear()
        _PREGENERATED_GREETING_CACHE[cache_key] = list(chunks)
    return chunks


async def get_or_pregenerate_greeting_wav_chunks(
    greeting_text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
) -> Tuple[List[bytes], UnifiedVoiceConfig]:
    """Return pre-synthesized WAV chunks for the initial greeting using UnifiedVoiceConfig."""
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    chunks = await _synth_wav_chunks_cached(greeting_text, validated=validated, cfg=cfg)
    return chunks, cfg


async def iter_pregenerated_greeting_wav_chunks(
    greeting_text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
) -> AsyncIterator[Tuple[bytes, UnifiedVoiceConfig]]:
    """Yield cached greeting prefix immediately (<25ms), streaming any customer-name tail concurrently."""
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    full_cached = _PREGENERATED_GREETING_CACHE.get((greeting_text.strip(), validated, cfg.speaker, cfg.pace))
    if full_cached:
        for wav in full_cached:
            yield wav, cfg
        return

    # Check if opening has shared prefix + tail (e.g. "Hello sir, MyShopzzy నుంచి Tarun మాట్లాడుతున్నా. మీరు మా website...")
    split_idx = greeting_text.rfind(". ")
    if split_idx > 15:
        prefix = greeting_text[: split_idx + 1].strip()
        tail = greeting_text[split_idx + 2 :].strip()
        prefix_cached = _PREGENERATED_GREETING_CACHE.get((prefix, validated, cfg.speaker, cfg.pace))
        if prefix_cached and tail:
            tail_task = asyncio.create_task(
                _synth_wav_chunks_cached(tail, validated=validated, cfg=cfg)
            )
            for wav in prefix_cached:
                yield wav, cfg
            tail_chunks = await tail_task
            for wav in tail_chunks:
                yield wav, cfg
            return

    # Check if name-known opening has customer-name question + pre-warmed fixed suffix ("నేను MyShopzzy నుంచి Tarun మాట్లాడుతున్నా.")
    q_idx = greeting_text.find("? ")
    if q_idx > 5:
        q_part = greeting_text[: q_idx + 1].strip()
        suffix_part = greeting_text[q_idx + 2 :].strip()
        suffix_cached = _PREGENERATED_GREETING_CACHE.get((suffix_part, validated, cfg.speaker, cfg.pace))
        if suffix_cached and q_part:
            comma_idx = q_part.find(", ")
            if 5 <= comma_idx <= 16:
                hello_prefix = q_part[: comma_idx + 1].strip()
                name_q = q_part[comma_idx + 2 :].strip()
                hello_cached = _PREGENERATED_GREETING_CACHE.get((hello_prefix, validated, cfg.speaker, cfg.pace))
                if hello_cached and name_q:
                    name_task = asyncio.create_task(
                        _synth_wav_chunks_cached(name_q, validated=validated, cfg=cfg)
                    )
                    assembled: List[bytes] = []
                    for wav in hello_cached:
                        assembled.append(wav)
                        yield wav, cfg
                    name_chunks = await name_task
                    for wav in name_chunks:
                        assembled.append(wav)
                        yield wav, cfg
                    for wav in suffix_cached:
                        assembled.append(wav)
                        yield wav, cfg
                    if len(_PREGENERATED_GREETING_CACHE) <= 180:
                        _PREGENERATED_GREETING_CACHE[(greeting_text.strip(), validated, cfg.speaker, cfg.pace)] = assembled
                    return
            q_chunks = await _synth_wav_chunks_cached(q_part, validated=validated, cfg=cfg)
            for wav in q_chunks:
                yield wav, cfg
            for wav in suffix_cached:
                yield wav, cfg
            return

    chunks = await _synth_wav_chunks_cached(greeting_text, validated=validated, cfg=cfg)
    for wav in chunks:
        yield wav, cfg


def get_reaction_pool_texts(*, language: str = "Telugu", honorific: str = "sir") -> List[str]:
    """Return short natural first-chunk reaction clips (0.4-0.8s) matched to customer context."""
    validated = validate_language(language)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    if validated == "English":
        return [
            f"Yeah, {hon}.",
            "Oh, I see.",
            "Oh nice.",
            "Right, right.",
            "Got it.",
            "Super.",
            "Good question.",
            "Sure.",
        ]
    if validated == "Hindi":
        hi_h = hon if hon in {"sir", "madam"} else "जी"
        return [
            f"हाँ {hi_h}.",
            "अच्छा!",
            "ओह, बढ़िया.",
            "ठीक है.",
            "समझ गया.",
            "सही है.",
            "अच्छा सवाल है.",
        ]
    return [
        f"హా {hon}.",
        "చెప్తా sir.",
        "అవును sir, కష్టమే.",
        "అర్థమైంది sir.",
        "సరే.",
        "అలాగా!",
        "అవునా sir!",
        "Super sir.",
        "చాలా బాగుంది.",
    ]


def pick_context_reaction(
    *,
    user_text: str,
    language: str = "Telugu",
    honorific: str = "sir",
    used_reactions: Optional[List[str]] = None,
) -> Optional[str]:
    """Select a context-appropriate short reaction (never cheerful reactions for complaints or doubts)."""
    validated = validate_language(language)
    used_norm = {
        str(u or "").strip().lower().rstrip(".!,।?")
        for u in (used_reactions or [])
        if u
    }
    low = (user_text or "").strip().lower()
    if not low:
        return None

    # Categorize strictly: complaints/problems first, then questions/doubts, then positive news/sharing
    is_problem = any(
        w in low
        for w in (
            "problem", "difficult", "issue", "hard", "slow", "delay", "time పో", "టైం పో",
            "టైం అంతా", "చెప్పడానికే", "కష్టం", "కష్టమే", "ప్రాబ్లమ్", "తప్పదు", "miss",
        )
    )
    is_question = (
        "?" in low
        or any(
            w in low
            for w in (
                "ఎంత", "ఎలా", "ఏంటి", "ఏమిటి", "ఏమేం", "దేనికి", "ఎందుకు", "price", "cost",
                "plan", "feature", "features", "how ", "what ", "why ", "explain", "details",
                "క్యా", "కైసే", "क्या", "कैसे", "कितना",
            )
        )
    )
    is_no_web = any(w in low for w in ("no website", "లేదు", "లేదండి", "నहीं"))
    is_business_share = (
        not is_problem
        and not is_question
        and any(
            w in low
            for w in (
                "shop", "store", "business", "sell", "selling", "instagram", "whatsapp",
                "vegetables", "fruits", "clothing", "grocery", "orders", "వస్తాయి", "రన్", "ఉంది",
            )
        )
    )

    if validated == "Telugu":
        hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
        if is_problem:
            ordered = ["అవును sir, కష్టమే.", "అర్థమైంది sir.", f"హా {hon}."]
        elif is_question:
            ordered = [f"హా {hon}.", "చెప్తా sir.", "అర్థమైంది sir."]
        elif is_no_web:
            ordered = ["అలాగా!", "అర్థమైంది sir.", f"హా {hon}."]
        elif is_business_share:
            ordered = ["Super sir.", "అవునా sir!", "చాలా బాగుంది.", f"హా {hon}."]
        else:
            ordered = [f"హా {hon}.", "సరే.", "అర్థమైంది sir."]
    elif validated == "English":
        hon = honorific if honorific in {"sir", "madam"} else "sir"
        if is_problem:
            ordered = ["I understand, sir.", "Got it.", f"Yeah, {hon}."]
        elif is_question:
            ordered = ["Sure.", f"Yeah, {hon}.", "I'll explain."]
        elif is_business_share:
            ordered = ["Super sir.", "Oh nice.", "Right, right.", "Got it."]
        else:
            ordered = [f"Yeah, {hon}.", "Got it.", "Sure."]
    else:
        hi_h = honorific if honorific in {"sir", "madam"} else "जी"
        if is_problem:
            ordered = ["समझ गया sir, मुश्किल है.", "ठीक है.", f"हाँ {hi_h}."]
        elif is_question:
            ordered = [f"हाँ {hi_h}.", "बताता हूँ sir.", "ठीक है."]
        elif is_business_share:
            ordered = ["बढ़िया sir.", "अच्छा!", "सही है.", f"हाँ {hi_h}."]
        else:
            ordered = [f"हाँ {hi_h}.", "ठीक है.", "समझ गया."]

    for cand in ordered:
        if cand.strip().lower().rstrip(".!,।?") not in used_norm:
            return cand
    return None


def get_cached_reaction_wav_chunks(
    reaction_text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
) -> Tuple[List[bytes], UnifiedVoiceConfig]:
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    clean = (reaction_text or "").strip()
    if not clean:
        return [], cfg
    cached = _PREGENERATED_GREETING_CACHE.get((clean, validated, cfg.speaker, cfg.pace))
    if cached:
        return list(cached), cfg
    for fb_lang in ("Telugu", "English", "Hindi"):
        fb_cfg = get_unified_voice_config(language=fb_lang, voice_id=voice_id, sample_rate=22050)
        fb = _PREGENERATED_GREETING_CACHE.get((clean, fb_lang, fb_cfg.speaker, fb_cfg.pace))
        if fb:
            return list(fb), fb_cfg
    return [], cfg


def get_backchannel_pool_texts(*, language: str = "Telugu") -> List[str]:
    """Very short soft backchannels emitted mid-speech without interrupting customer turn."""
    validated = validate_language(language)
    if validated == "English":
        return ["Mm-hmm.", "Yeah.", "Right."]
    if validated == "Hindi":
        return ["हाँ.", "जी.", "हम्म."]
    return ["హా.", "అవును.", "హ్మ్."]


def get_cached_backchannel_wav_chunks(
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    used_backchannels: Optional[List[str]] = None,
) -> Tuple[List[bytes], str, UnifiedVoiceConfig]:
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    pool = get_backchannel_pool_texts(language=validated)
    used_norm = {str(u or "").strip().lower().rstrip(".!,।") for u in (used_backchannels or []) if u}
    for cand in pool:
        if cand.strip().lower().rstrip(".!,।") not in used_norm:
            cached = _PREGENERATED_GREETING_CACHE.get((cand.strip(), validated, cfg.speaker, cfg.pace))
            if cached:
                return list(cached), cand, cfg
    for cand in pool:
        cached = _PREGENERATED_GREETING_CACHE.get((cand.strip(), validated, cfg.speaker, cfg.pace))
        if cached:
            return list(cached), cand, cfg
    return [], pool[0] if pool else "", cfg


def get_filler_pool_texts(*, language: str = "Telugu", honorific: str = "sir") -> List[str]:
    """Return natural non-repeating backchannel filler pool (never 'ఒక్క second')."""
    validated = validate_language(language)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    if validated == "English":
        h = f", {hon}" if hon in {"sir", "madam"} else ""
        return [
            f"Yes{h}.",
            f"Right{h}.",
            "I see.",
            f"Sure{h}.",
            f"Got it{h}.",
            f"Good question{h}.",
        ]
    if validated == "Hindi":
        hi_h = f" {hon}" if hon in {"sir", "madam"} else " जी"
        return [
            f"हाँ{hi_h}.",
            "जी बिल्कुल.",
            "अच्छा.",
            f"ठीक है{hi_h}.",
            f"समझ गया{hi_h}.",
            f"अच्छा सवाल है{hi_h}.",
        ]
    return [
        f"హా {hon}.",
        f"అవును {hon}.",
        "ఓ, అలాగా.",
        f"సరే {hon}.",
        f"అర్థమైంది {hon}.",
        f"మంచి question {hon}.",
    ]


def _pick_unused_filler(
    *,
    language: str = "Telugu",
    honorific: str = "sir",
    used_fillers: Optional[List[str]] = None,
) -> Optional[str]:
    pool = get_filler_pool_texts(language=language, honorific=honorific)
    used_norm = {str(u or "").strip().lower().rstrip(".!,।") for u in (used_fillers or []) if u}
    for cand in pool:
        if cand.strip().lower().rstrip(".!,।") not in used_norm:
            return cand
    return None


def get_cached_filler_wav_chunks(
    *,
    language: str = "Telugu",
    honorific: str = "sir",
    voice_id: Optional[str] = None,
    used_fillers: Optional[List[str]] = None,
) -> Tuple[List[bytes], str, UnifiedVoiceConfig]:
    """Return pre-warmed non-repeating filler WAV chunks synchronously if cached."""
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    filler_text = _pick_unused_filler(
        language=validated, honorific=honorific, used_fillers=used_fillers
    )
    if not filler_text:
        return [], "", cfg
    cached = _PREGENERATED_GREETING_CACHE.get((filler_text.strip(), validated, cfg.speaker, cfg.pace))
    return (list(cached) if cached else []), filler_text, cfg


async def get_or_synth_filler_wav_chunks(
    *,
    language: str = "Telugu",
    honorific: str = "sir",
    voice_id: Optional[str] = None,
    used_fillers: Optional[List[str]] = None,
    use_ws_stream: bool = True,
) -> Tuple[List[bytes], str, UnifiedVoiceConfig]:
    """Return cached or live WS-synthesized non-repeating filler using the identical Tarun live voice pipeline."""
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    filler_text = _pick_unused_filler(
        language=validated, honorific=honorific, used_fillers=used_fillers
    )
    if not filler_text:
        return [], "", cfg
    chunks = await _synth_wav_chunks_cached(
        filler_text,
        validated=validated,
        cfg=cfg,
        use_ws_stream=use_ws_stream,
    )
    return chunks, filler_text, cfg


def get_cached_static_reply_wav_chunks(
    text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
) -> Tuple[List[bytes], UnifiedVoiceConfig]:
    """Return pre-warmed WAV chunks for deterministic FAQ / Step-B replies synchronously if cached."""
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    key = ((text or "").strip(), validated, cfg.speaker, cfg.pace)
    cached = _PREGENERATED_GREETING_CACHE.get(key)
    return (list(cached) if cached else []), cfg


_TELEPHONY_SPEAKER_BY_LANG: Dict[str, str] = {
    "English": settings.TELEPHONY_TTS_SPEAKER_EN,
    "Telugu": settings.TELEPHONY_TTS_SPEAKER_TE,
    "Hindi": settings.TELEPHONY_TTS_SPEAKER_HI,
}


def resolve_telephony_speaker(language: str, voice_id: Optional[str] = None) -> str:
    """Resolve the most natural human conversational Bulbul V4 Flash speaker for telephone calls."""
    if voice_id and any(v["voice_id"] == voice_id for v in SARVAM_VOICE_CATALOG):
        return voice_id
    return _TELEPHONY_SPEAKER_BY_LANG.get(language, settings.TELEPHONY_TTS_SPEAKER_EN)


_ACTIVE_CLONE_CACHE: Dict[str, Tuple[float, Optional[Dict[str, str]]]] = {}
_ACTIVE_CLONE_TTL_SECONDS = 10.0


def invalidate_active_cloned_voice_cache() -> None:
    _ACTIVE_CLONE_CACHE.clear()


def resolve_active_cloned_voice(db: Optional[Session]) -> Optional[Dict[str, str]]:
    """Return active personal VoiceProfile metadata from PostgreSQL when present."""
    if db is None:
        return None
    try:
        bind_obj = db.get_bind()
        bind_key = f"{bind_obj.url}#{id(bind_obj)}"
    except Exception:
        bind_key = "default"
    now = time.monotonic()
    cached = _ACTIVE_CLONE_CACHE.get(bind_key)
    if cached is not None and (now - cached[0]) <= _ACTIVE_CLONE_TTL_SECONDS:
        return dict(cached[1]) if cached[1] is not None else None
    try:
        from app.repositories.voice_profile_repository import VoiceProfileRepository

        profile = VoiceProfileRepository(db).get_active()
        if profile is None or not (profile.provider_voice_id or "").strip():
            result = None
        else:
            result = {
                "id": str(profile.id),
                "voice_name": profile.voice_name,
                "voice_id": profile.provider_voice_id.strip(),
                "reference_language": profile.reference_language,
                "status": profile.status,
            }
        if len(_ACTIVE_CLONE_CACHE) > 24:
            _ACTIVE_CLONE_CACHE.clear()
        _ACTIVE_CLONE_CACHE[bind_key] = (now, dict(result) if result is not None else None)
        return result
    except Exception:
        return None


def mask_voice_id(voice_id: Optional[str]) -> str:
    clean = (voice_id or "").strip()
    if len(clean) <= 10:
        return clean
    return f"{clean[:8]}...{clean[-4:]}"


def resolve_configured_speech_pace(
    db: Optional[Session] = None,
    pace_override: Optional[float] = None,
) -> float:
    """Resolve persisted Admin speech_pace setting or SARVAM_TTS_PACE within Sarvam's [0.5, 2.0] range."""
    if pace_override is not None:
        return round(max(0.5, min(2.0, float(pace_override))), 2)
    if db is not None:
        try:
            from app.services.settings_service import SettingsService

            setting = SettingsService(db).get_or_create_default()
            val = getattr(setting, "speech_pace", None)
            if val is not None:
                return round(max(0.5, min(2.0, float(val))), 2)
        except Exception:
            pass
    default_val = float(getattr(settings, "SARVAM_TTS_PACE", 0.98))
    return round(max(0.5, min(2.0, default_val)), 2)


def get_sarvam_tts_status(db: Optional[Session] = None) -> Dict[str, Any]:
    """Report Sarvam Bulbul v4 Flash + active cloned voice status without exposing keys."""
    configured = bool((settings.SARVAM_API_KEY or "").strip())
    active_clone = resolve_active_cloned_voice(db)
    configured_pace = resolve_configured_speech_pace(db)
    return {
        "provider": "sarvam_voice_cloning" if active_clone else "sarvam",
        "configured_provider": "sarvam_voice_cloning" if active_clone else "sarvam",
        "model": settings.SARVAM_TTS_MODEL,
        "speech_pace": configured_pace,
        "local": False,
        "configured": configured,
        "ready": configured,
        "status": "Ready" if configured else "Missing SARVAM_API_KEY",
        "streaming_supported": True,
        "cloned_voice_active": active_clone is not None,
        "active_cloned_voice": active_clone,
        "voices": SARVAM_VOICE_CATALOG,
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
    }


async def synthesize_sarvam_tts(
    text: str,
    *,
    db: Optional[Session] = None,
    language: str = "English",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    output_audio_codec: str = "mp3",
    sample_rate: int = 22050,
    pace: Optional[float] = None,
    temperature: Optional[float] = None,
    pitch: Optional[float] = None,
    loudness: Optional[float] = None,
    enable_preprocessing: bool = True,
) -> SarvamTtsResult:
    """Synthesize speech asynchronously via Sarvam Bulbul with prepare_for_speech normalization."""
    validated = validate_language(language)
    clean_text = prepare_for_speech(text, language=validated)
    if not clean_text:
        raise SarvamTtsError("EMPTY_TTS_TEXT", "Cannot synthesize empty text.")
    if len(clean_text) > 2500:
        clean_text = clean_text[:2500]

    api_key = (settings.SARVAM_API_KEY or "").strip()
    if not api_key:
        raise SarvamTtsError(
            "SARVAM_API_KEY_MISSING",
            "SARVAM_API_KEY is not configured in backend/.env.",
        )

    cfg = get_unified_voice_config(
        language=validated,
        voice_id=voice_id or settings.SARVAM_TTS_SPEAKER_TE,
        model=model,
        pace=pace,
        sample_rate=sample_rate,
    )
    effective_model = cfg.model
    lang_code = SARVAM_TTS_LANGUAGE_CODES[validated]
    speaker = cfg.speaker if voice_id else resolve_sarvam_speaker(validated, voice_id=None, model=effective_model)
    effective_pace = cfg.pace
    effective_temp = cfg.temperature if temperature is None else float(temperature)
    effective_pitch = cfg.pitch if pitch is None else float(pitch)

    logger.info(
        "SARVAM_TTS_CALL path=rest model=%s speaker=%s lang=%s lang_code=%s pace=%s pitch=%s temp=%s codec=%s",
        effective_model,
        speaker,
        validated,
        lang_code,
        effective_pace,
        effective_pitch,
        effective_temp,
        output_audio_codec,
    )

    t0 = time.perf_counter()
    response = None
    last_exc: Optional[Exception] = None

    for attempt in range(3):
        try:
            client = _get_sarvam_tts_client(api_key)
            tts_kwargs: Dict[str, Any] = {
                "text": clean_text,
                "language_code": lang_code,
                "speaker": speaker,
                "model": effective_model,
                "pace": effective_pace,
                "speech_sample_rate": sample_rate,
                "output_audio_codec": output_audio_codec,
                "enable_preprocessing": enable_preprocessing,
                "temperature": effective_temp,
                "pitch": effective_pitch,
            }
            if loudness is not None:
                tts_kwargs["loudness"] = float(loudness)
            response = await asyncio.wait_for(
                client.text_to_speech.convert(**tts_kwargs),
                timeout=settings.SARVAM_TIMEOUT_SECONDS,
            )
            break
        except asyncio.TimeoutError as exc:
            last_exc = exc
            if attempt < 2:
                await asyncio.sleep(0.3 * (2**attempt))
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
                raise SarvamTtsError(
                    "SARVAM_CREDITS_EXHAUSTED",
                    "Sarvam TTS credits exhausted (402). Top up credits or update SARVAM_API_KEY in backend/.env.",
                ) from exc
            if any(token in err_str for token in ("401", "403", "unauthorized", "invalid api key")):
                raise SarvamTtsError(
                    "INVALID_SARVAM_API_KEY",
                    "Sarvam API key was rejected during TTS.",
                ) from exc
            if attempt < 2 and any(token in err_str for token in ("429", "502", "503", "504", "timeout")):
                await asyncio.sleep(0.35 * (2**attempt))
                continue
            raise SarvamTtsError(
                "SARVAM_TTS_FAILED",
                f"Sarvam TTS failed ({exc.__class__.__name__}).",
            ) from exc

    if response is None or not getattr(response, "audios", None):
        raise SarvamTtsError(
            "SARVAM_TTS_EMPTY",
            f"Sarvam TTS returned no audio ({last_exc.__class__.__name__ if last_exc else 'empty'}).",
        )

    raw_bytes = base64.b64decode(response.audios[0])
    media_type = "audio/wav" if output_audio_codec == "wav" else "audio/mpeg"
    return SarvamTtsResult(
        audio_bytes=raw_bytes,
        media_type=media_type,
        provider="sarvam",
        voice_id=speaker,
        sample_rate=sample_rate,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


async def synthesize_preferred_speech(
    text: str,
    *,
    db: Optional[Session] = None,
    cloned_voice_id: Optional[str] = None,
    language: str = "English",
    voice_id: Optional[str] = None,
    output_audio_codec: str = "mp3",
    sample_rate: int = 24000,
    pace: Optional[float] = None,
    prefer_stream: bool = True,
    fallback_fn: Optional[Any] = None,
) -> SarvamTtsResult:
    """Use active personal cloned voice via Sarvam Voice Cloning, falling back to Bulbul v4 Flash only if unavailable/failed."""
    validated = validate_language(language)
    effective_pace = resolve_configured_speech_pace(db, pace)
    target_clone_id = (cloned_voice_id or "").strip()
    if not target_clone_id and db is not None:
        active_clone = resolve_active_cloned_voice(db)
        if active_clone:
            target_clone_id = active_clone["voice_id"]

    if target_clone_id:
        from app.services.voice_cloning_service import (
            VoiceCloningError,
            synthesize_cloned_speech,
            synthesize_cloned_speech_streamed,
        )

        try:
            fn = synthesize_cloned_speech_streamed if prefer_stream else synthesize_cloned_speech
            cloned_res = await fn(
                text,
                voice_id=target_clone_id,
                language=validated,
                output_audio_codec=output_audio_codec,
                sample_rate=sample_rate,
                pace=effective_pace,
            )
            return SarvamTtsResult(
                audio_bytes=cloned_res.audio_bytes,
                media_type=cloned_res.media_type,
                provider="sarvam_voice_cloning",
                voice_id=cloned_res.voice_id,
                sample_rate=cloned_res.sample_rate,
                latency_ms=cloned_res.latency_ms,
            )
        except VoiceCloningError as exc:
            logger.warning(
                "Cloned voice synthesis failed (code=%s voice=%s); falling back to Bulbul v4 Flash.",
                exc.code,
                mask_voice_id(target_clone_id),
            )
        except Exception as exc:
            logger.warning(
                "Cloned voice synthesis failed (%s voice=%s); falling back to Bulbul v4 Flash.",
                exc.__class__.__name__,
                mask_voice_id(target_clone_id),
            )

    bulbul_fn = fallback_fn or synthesize_sarvam_tts
    return await bulbul_fn(
        text,
        language=validated,
        voice_id=voice_id,
        output_audio_codec=output_audio_codec,
        sample_rate=22050 if sample_rate == 24000 else sample_rate,
        pace=effective_pace,
    )


async def stream_sarvam_tts_websocket(
    text_segments: AsyncIterator[str],
    *,
    db: Optional[Session] = None,
    language: str = "English",
    voice_id: Optional[str] = None,
    model: Optional[str] = None,
    sample_rate: int = 22050,
    output_audio_codec: str = "mp3",
    pace: Optional[float] = None,
    temperature: Optional[float] = None,
    pitch: float = 0.0,
    min_buffer_size: int = 30,
    max_chunk_length: int = 110,
) -> AsyncIterator[Tuple[bytes, str, str]]:
    """Stream text segments into Sarvam Bulbul WS with prepare_for_speech normalization and yield audio chunks."""
    api_key = (settings.SARVAM_API_KEY or "").strip()
    if not api_key:
        raise SarvamTtsError("SARVAM_API_KEY_MISSING", "SARVAM_API_KEY is not configured.")

    validated = validate_language(language)
    cfg = get_unified_voice_config(
        language=validated,
        voice_id=voice_id or settings.SARVAM_TTS_SPEAKER_TE,
        model=model,
        pace=pace,
        sample_rate=sample_rate,
    )
    effective_model = cfg.model
    lang_code = SARVAM_TTS_LANGUAGE_CODES[validated]
    speaker = cfg.speaker if voice_id else resolve_sarvam_speaker(validated, voice_id=None, model=effective_model)
    effective_pace = cfg.pace
    effective_temp = cfg.temperature if temperature is None else float(temperature)
    effective_pitch = cfg.pitch if pitch is None else float(pitch)
    media_type = (
        "audio/pcm"
        if output_audio_codec == "linear16"
        else ("audio/wav" if output_audio_codec == "wav" else "audio/mpeg")
    )

    logger.info(
        "SARVAM_TTS_CALL path=ws_stream model=%s speaker=%s lang=%s lang_code=%s pace=%s pitch=%s temp=%s codec=%s",
        effective_model,
        speaker,
        validated,
        lang_code,
        effective_pace,
        effective_pitch,
        effective_temp,
        output_audio_codec,
    )

    min_buf = max(30, int(min_buffer_size))
    api_key = refresh_sarvam_api_key_from_env(api_key) or api_key
    client = _get_sarvam_tts_client(api_key)
    async with client.text_to_speech_streaming.connect(
        model=effective_model,
        send_completion_event="true",
    ) as ws:
        cfg_kwargs: Dict[str, Any] = {
            "target_language_code": lang_code,
            "speaker": speaker,
            "pitch": effective_pitch,
            "pace": effective_pace,
            "speech_sample_rate": sample_rate,
            "output_audio_codec": output_audio_codec,
            "enable_preprocessing": True,
            "min_buffer_size": min_buf,
            "max_chunk_length": max_chunk_length,
            "temperature": effective_temp,
        }
        await ws.configure(**cfg_kwargs)

        out_q: asyncio.Queue[Optional[Tuple[str, Any]]] = asyncio.Queue(maxsize=64)
        flushes_sent = 0
        finals_seen = 0
        unflushed = False
        done_sending = False

        async def _reader() -> None:
            try:
                async for msg in ws:
                    msg_type = getattr(msg, "type", None) or (msg.get("type") if isinstance(msg, dict) else None)
                    data = getattr(msg, "data", None) if not isinstance(msg, dict) else msg.get("data")
                    if msg_type == "audio" and data is not None:
                        b64 = getattr(data, "audio", None) or (data.get("audio") if isinstance(data, dict) else None)
                        if b64:
                            await out_q.put(("audio", base64.b64decode(b64)))
                    elif msg_type == "event" and data is not None:
                        ev = getattr(data, "event_type", None) or (data.get("event_type") if isinstance(data, dict) else None)
                        if ev == "final":
                            await out_q.put(("final", None))
                    elif msg_type == "error" and data is not None:
                        await out_q.put(("error", data))
            finally:
                await out_q.put(None)

        async def _sender() -> None:
            nonlocal flushes_sent, unflushed, done_sending
            seg_idx = 0
            async for seg in text_segments:
                clean = prepare_for_speech(seg, language=validated)
                if not clean:
                    continue
                await ws.convert(clean[:2500])
                unflushed = True
                if seg_idx == 0:
                    flushes_sent += 1
                    unflushed = False
                    await ws.flush()
                seg_idx += 1
            if unflushed:
                flushes_sent += 1
                unflushed = False
                await ws.flush()
            done_sending = True
            await out_q.put(("sender_done", None))

        recv_task = asyncio.create_task(_reader())
        send_task = asyncio.create_task(_sender())
        try:
            while True:
                item = await asyncio.wait_for(out_q.get(), timeout=12.0)
                if item is None:
                    break
                kind, payload = item
                if kind == "audio":
                    yield payload, media_type, speaker
                elif kind == "final":
                    finals_seen += 1
                    if done_sending and finals_seen >= flushes_sent:
                        break
                elif kind == "sender_done":
                    if flushes_sent == 0 or finals_seen >= flushes_sent:
                        break
                elif kind == "error":
                    err_msg = (
                        getattr(payload, "message", None)
                        or (payload.get("message") if isinstance(payload, dict) else None)
                        or str(payload)
                    )
                    err_code = (
                        getattr(payload, "code", None)
                        or (payload.get("code") if isinstance(payload, dict) else None)
                    )
                    if str(err_code) in {"401", "402", "403"}:
                        refresh_sarvam_api_key_from_env(api_key)
                    logger.warning("Sarvam streaming TTS error code=%s detail=%s", err_code, err_msg)
                    raise SarvamTtsError(
                        "SARVAM_TTS_WS_ERROR",
                        f"Sarvam streaming TTS failed ({err_code or 'error'}): {err_msg}",
                    )
        finally:
            for t in (send_task, recv_task):
                if not t.done():
                    t.cancel()
                    try:
                        await t
                    except (asyncio.CancelledError, Exception):
                        pass
