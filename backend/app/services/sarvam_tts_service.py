"""Sarvam AI Bulbul v4 Flash Text-to-Speech service supporting REST & low-latency streaming audio."""

import asyncio
import base64
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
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
_TTS_DISK_CACHE_DIR = Path(__file__).resolve().parents[2] / "tts_cache"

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


_TELUGU_ENGLISH_WORD_MAP: Tuple[Tuple[str, str], ...] = (
    ("మ్యాన్యువల్ గా చెక్", "manually check"),
    ("మ్యాన్యువల్గా చెక్", "manually check"),
    ("మాన్యువల్ గా చెక్", "manually check"),
    ("కోడింగ్ నాలెడ్జ్", "coding knowledge"),
    ("మ్యాన్యువల్ గా", "manually"),
    ("మ్యాన్యువల్గా", "manually"),
    ("మాన్యువల్ గా", "manually"),
    ("మ్యాన్యువల్", "manually"),
    ("మాన్యువల్", "manually"),
    ("మై షాప్‌జీ", "MyShopzzy"),
    ("మైషాప్‌జీ", "MyShopzzy"),
    ("మై షాప్ జీ", "MyShopzzy"),
    ("మై షాప్జీ", "MyShopzzy"),
    ("మైషాప్జీ", "MyShopzzy"),
    ("వెబ్‌సైట్", "website"),
    ("వెబ్సైట్", "website"),
    ("వెబ్ సైట్", "website"),
    ("ఇన్‌స్టాగ్రామ్", "Instagram"),
    ("ఇన్స్టాగ్రామ్", "Instagram"),
    ("ఇన్‌స్టా", "Instagram"),
    ("ఇన్స్టా", "Instagram"),
    ("వాట్సాప్", "WhatsApp"),
    ("వాట్సప్", "WhatsApp"),
    ("షిప్‌రాకెట్", "Shiprocket"),
    ("షిప్రాకెట్", "Shiprocket"),
    ("డైలీ", "daily"),
    ("కస్టమర్స్", "customers"),
    ("కస్టమర్లు", "customers"),
    ("కస్టమర్", "customer"),
    ("కోడింగ్", "coding"),
    ("నాలెడ్జ్", "knowledge"),
    ("బిజినెస్", "business"),
    ("ఆర్డర్స్", "orders"),
    ("ఆర్డర్లు", "orders"),
    ("ఆర్డర్", "order"),
    ("ప్రొడక్ట్స్", "products"),
    ("ప్రోడక్ట్స్", "products"),
    ("ప్రొడక్ట్", "product"),
    ("ఫీచర్స్", "features"),
    ("ఫీచర్", "feature"),
    ("డెలివరీ", "delivery"),
    ("బిల్లింగ్", "billing"),
    ("బిల్లు", "bill"),
    ("బిల్", "bill"),
    ("పేమెంట్", "payment"),
    ("కమిషన్", "commission"),
    ("స్టాక్", "stock"),
    ("డెమో", "demo"),
    ("ట్రయల్", "trial"),
    ("ప్లాన్స్", "plans"),
    ("ప్లాన్", "plan"),
    ("డిస్కౌంట్", "discount"),
    ("కూపన్స్", "coupons"),
    ("కూపన్", "coupon"),
    ("కొరియర్", "courier"),
    ("పార్సెల్", "parcel"),
    ("అకౌంట్", "account"),
    ("బ్యాంక్", "bank"),
    ("నెంబర్", "number"),
    ("నంబర్", "number"),
    ("స్క్రీన్", "screen"),
    ("యాప్", "app"),
    ("ఫోన్", "phone"),
    ("చెక్", "check"),
    ("ఈజీగా", "easy గా"),
    ("ఈజీ గా", "easy గా"),
    ("థాంక్యూ", "thank you"),
    ("సూపర్", "super"),
    ("ఫ్రీ", "free"),
    ("సార్", "sir"),
)

_TELUGU_SUFFIX_CHARS = ("లో", "కి", "కు", "కే", "తో", "ని", "ను", "లా", "గా", "పై")


def normalize_telugu_script_english_to_latin(text: str) -> str:
    """Convert Telugu-transliterated English loanwords back to English Latin letters for Sarvam TTS."""
    out = text or ""
    if not out:
        return ""
    for te_word, en_word in _TELUGU_ENGLISH_WORD_MAP:
        escaped = re.escape(te_word)
        pattern = re.compile(rf"(?<!\w){escaped}(?:-?(?:{'|'.join(_TELUGU_SUFFIX_CHARS)}))?(?=\s|[.,!?।]|$)")

        def _repl(m: re.Match, en: str = en_word, base_len: int = len(te_word)) -> str:
            matched = m.group(0)
            suffix = matched[base_len:].lstrip("-")
            return f"{en} {suffix}".strip() if suffix else en

        out = pattern.sub(_repl, out)
    out = re.sub(r"([A-Za-z])-(?=[\u0C00-\u0C7F])", r"\1 ", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out


def prepare_for_speech(
    text: str,
    *,
    language: str = "English",
    for_tts: bool = True,
    convert_all_digits: bool = False,
) -> str:
    """Normalize prices, broken Telugu characters, abbreviations, brand names, and pauses for TTS."""
    clean = (text or "").strip()
    if not clean:
        return ""

    # Repair split Telugu vowel signs/virama (e.g. 'వార ో' -> 'వారో'), broken particles ('నేను గా '), and stray symbols
    clean = clean.replace("\ufffd", "")
    clean = re.sub(r"([\u0C15-\u0C39\u0C58-\u0C5A])\s+([\u0C01-\u0C03\u0C3E-\u0C4D\u0C55-\u0C56\u0C62-\u0C63])", r"\1\2", clean)
    clean = re.sub(r"(?:(?<=^)|(?<=[\s.,!?।A-Za-z0-9]))[\u0C01-\u0C03\u0C3E-\u0C4D\u0C55-\u0C56\u0C62-\u0C63]+", "", clean)
    clean = re.sub(r"\b(నేను|మీరు|ఇది|అది)\s+గా(?=\s+(?:చెప్తా|చూపిస్తా|ఉంటా|చేస్తా))", r"\1", clean)
    clean = re.sub(r"(?<=\s)(కి|లో|గా|తో|ని)\s+\1(?=\s|[.!?,]|$)", r"\1", clean)
    clean = re.sub(r"[~^{}|\\<>#]", " ", clean)
    if for_tts:
        clean = re.sub(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+)\.([A-Za-z]{2,})\b", r"\1 at \2 dot \3", clean)

    clean = re.sub(r"</?(?:speak|break|prosody|emphasis|say-as|sub|phoneme|audio|p|s)\b[^>]*>", " ", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\.{3,}", "…", clean)
    clean = re.sub(r"(?:అచ్ఛా|అచ్చా)[!,.\s]*", "", clean)
    clean = re.sub(r"\b(?:achch?a|haan)\b[!,.\s]*", "", clean, flags=re.IGNORECASE)
    clean = _CITATION_STRIP_RE.sub("", clean)
    clean = _MARKDOWN_STRIP_RE.sub("", clean)
    clean = _MARKDOWN_EDGE_UNDERSCORE_RE.sub("", clean)

    # Never speak banned phrases, software jargon, or mix 'sir'/'madam' with 'అండి' in one sentence
    clean = re.sub(r"నమస్కారం\s+అండి[!,.\s]*", "Hello sir, ", clean)
    clean = re.sub(r"\b(?:web(?:site)?\s+visitor|web\s+voice\s+visitor)\b", "customer", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*,?\s*మరియు\s+", ", ఇంకా ", clean)
    clean = re.sub(r"మై\s*షాప్\u200c?\s*జీ|మైషాప్\u200c?జీ", "MyShopzzy", clean)
    if re.search(r"\b(?:sir|madam)\b", clean, flags=re.IGNORECASE) and "అండి" in clean:
        parts = []
        for s in re.split(r"(?<=[.!?।])\s+", clean):
            if re.search(r"\b(?:sir|madam)\b", s, flags=re.IGNORECASE) and "అండి" in s:
                s = re.sub(r"(?:,?\s*అండి\b|అండి\s*,?)", "", s)
                s = re.sub(r"\s+([,.!?])", r"\1", s)
            parts.append(s)
        clean = " ".join(p.strip() for p in parts if p.strip())

    # Normalize line breaks / dashes without injecting extra comma pauses; replace semicolons cleanly
    clean = re.sub(r"\s*[\r\n]+\s*[-•*]?\s*", " ", clean)
    clean = re.sub(
        r"(\d+(?:\s*(?:AM|PM))?)\s*[-–]\s*(\d+(?:\s*(?:AM|PM))?)",
        r"\1 to \2",
        clean,
        flags=re.IGNORECASE,
    )
    clean = clean.replace("&", " and ").replace(";", ".")
    clean = re.sub(r"\s*[—–]\s*", " ", clean)
    clean = re.sub(r"\s+[-]\s+", " ", clean)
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
        clean = re.sub(r"\b(?:classic|table)\s+views?\b", "order list", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bSKUs?\b", "products", clean, flags=re.IGNORECASE)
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
                spoken_w = " ".join(_int_to_words(int(ch)) for ch in raw_num)
            else:
                try:
                    spoken_w = _int_to_words(int(raw_num))
                except ValueError:
                    spoken_w = raw_num
            prefix_sp = " " if (m.start() > 0 and clean[m.start() - 1].isalpha()) else ""
            suffix_sp = " " if (m.end() < len(clean) and clean[m.end()].isalpha()) else ""
            return f"{prefix_sp}{spoken_w}{suffix_sp}"

        clean = re.sub(r"\d+(?:,\d+)*", _repl_digits, clean)

    if for_tts:
        # Remove artificial commas before/after short English words (keeps LLM-written clause commas between Telugu clauses)
        clean = re.sub(r"([\u0C00-\u0C7F\u0900-\u097F])\s*,\s*(?=[A-Za-z]{1,14}\b)", r"\1 ", clean)
        clean = re.sub(r"\b([A-Za-z]{1,14})\s*,\s*(?=[\u0C00-\u0C7F\u0900-\u097FA-Za-z])", r"\1 ", clean)

        # Keep clean unhyphenated English words for smoother Sarvam Bulbul te-IN flow (tested empirically)
        clean = re.sub(r"\bINR\b", "Indian Rupees", clean)
        clean = re.sub(r"\bUSD\b", "US Dollars", clean)
        clean = normalize_telugu_script_english_to_latin(clean)
        clean = re.sub(r"\bMyShopzzy\b", "MyShopzzy", clean, flags=re.IGNORECASE)
    else:
        clean = normalize_telugu_script_english_to_latin(clean)

    # Collapse stray duplicate commas without adding any new pauses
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
    "Hindi": "en-IN",  # Hindi TTS path disabled: Telugu & English only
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
        "name": "Kavitha (Telugu · Conversational Female)",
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
    "Hindi": settings.SARVAM_TTS_SPEAKER_EN,
}

# Keep ellipsis ('...' / '…') inside continuing sentences like 'అంటే…' without splitting to TTS prematurely.
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<!\.\.)(?:(?:\.(?!\.))|[!?।॥]+|\n+)(?=\s|$)")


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
    """Extract only full sentence segments (never splitting inside sentences or at commas)."""
    if not buffer:
        return "", ""
    if flush:
        clean = buffer.strip()
        return clean, ""

    min_sentence_chars = 6
    for match in _SENTENCE_SPLIT_RE.finditer(buffer):
        end_idx = match.end()
        candidate = buffer[:end_idx].strip()
        if len(candidate) >= min_sentence_chars or match.group(0).startswith(("\n", "!", "?", "।", "॥")):
            return candidate, buffer[end_idx:].lstrip()

    return "", buffer


def trim_pcm_silence(
    pcm: bytes,
    *,
    sample_rate: int = 22050,
    max_head_ms: int = 35,
    max_tail_ms: int = 45,
    sentence_end: bool = False,
    threshold: int = 160,
    trim_head: bool = True,
    trim_tail: bool = True,
) -> bytes:
    """Trim dead digital silence from PCM16 mono edges (<=80ms at joins; <=250ms natural sentence tail)."""
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 1600 or (not trim_head and not trim_tail):
        return pcm[:usable]
    import array as _arr

    samples = _arr.array("h")
    samples.frombytes(pcm[:usable])
    n_samp = len(samples)
    start_i = 0
    if trim_head:
        while start_i < n_samp and abs(samples[start_i]) <= threshold:
            start_i += 1
    end_i = n_samp - 1
    if trim_tail:
        while end_i > start_i and abs(samples[end_i]) <= threshold:
            end_i -= 1
    if end_i <= start_i:
        return pcm[:usable]
    eff_tail_ms = max(max_tail_ms, 250) if sentence_end else max_tail_ms
    pad_head = min(start_i, max(1, int(sample_rate * (max_head_ms / 1000.0)))) if trim_head else 0
    pad_tail = min((n_samp - 1) - end_i, max(1, int(sample_rate * (eff_tail_ms / 1000.0)))) if trim_tail else 0
    slice_start = max(0, start_i - pad_head) if trim_head else 0
    slice_end = min(n_samp, end_i + 1 + pad_tail) if trim_tail else n_samp
    trimmed = samples[slice_start:slice_end]
    return trimmed.tobytes() if len(trimmed) >= 800 else pcm[:usable]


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


def build_tts_disk_cache_path(
    *,
    provider: str,
    model: str,
    voice_id: str,
    clean_text: str,
    validated: str,
    sample_rate: int = 22050,
    pace: float = 1.0,
    temperature: float = 0.0,
    pitch: float = 0.0,
) -> Path:
    prov = re.sub(r"[^a-z0-9_-]", "", (provider or "sarvam").strip().lower()) or "sarvam"
    sig = f"{prov}|{model}|{voice_id}|{pace:.3f}|{temperature:.3f}|{pitch:.3f}|{sample_rate}|{validated}|{clean_text}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
    return _TTS_DISK_CACHE_DIR / f"{prov}_{digest}.wav"


def _tts_disk_cache_path(
    clean_text: str,
    validated: str,
    cfg: UnifiedVoiceConfig,
    *,
    provider: str = "sarvam",
) -> Path:
    return build_tts_disk_cache_path(
        provider=provider,
        model=cfg.model,
        voice_id=cfg.speaker,
        clean_text=clean_text,
        validated=validated,
        sample_rate=cfg.sample_rate,
        pace=cfg.pace,
        temperature=cfg.temperature,
        pitch=cfg.pitch,
    )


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

    disk_path = _tts_disk_cache_path(clean, validated, cfg)
    use_disk_cache = os.getenv("PYTEST_CURRENT_TEST") is None
    if use_disk_cache and disk_path.exists():
        try:
            disk_wav = disk_path.read_bytes()
            if len(disk_wav) > 44 and disk_wav[:4] == b"RIFF":
                if len(_PREGENERATED_GREETING_CACHE) > 200:
                    _PREGENERATED_GREETING_CACHE.clear()
                _PREGENERATED_GREETING_CACHE[cache_key] = [disk_wav]
                return [disk_wav]
        except Exception:
            pass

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

    pcm = trim_pcm_silence(
        pcm,
        sample_rate=cfg.sample_rate,
        max_head_ms=35,
        max_tail_ms=45,
        sentence_end=clean.endswith((".", "!", "?", "।")),
    )
    chunks = [pcm_to_wav_bytes(pcm, sample_rate=cfg.sample_rate)] if pcm else []
    if chunks:
        if len(_PREGENERATED_GREETING_CACHE) > 200:
            _PREGENERATED_GREETING_CACHE.clear()
        _PREGENERATED_GREETING_CACHE[cache_key] = list(chunks)
        if use_disk_cache:
            try:
                _TTS_DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp_p = disk_path.with_suffix(".wav.tmp")
                tmp_p.write_bytes(chunks[0])
                tmp_p.replace(disk_path)
            except Exception:
                pass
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
    """Yield cached greeting sentence WAV intact (zero mid-sentence or comma splitting)."""
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    full_cached = _PREGENERATED_GREETING_CACHE.get((greeting_text.strip(), validated, cfg.speaker, cfg.pace))
    if full_cached:
        for wav in full_cached:
            yield wav, cfg
        return

    # Split ONLY at full sentence end if pre-warmed sentence exists separately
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

    q_idx = greeting_text.find("? ")
    if q_idx > 5:
        q_part = greeting_text[: q_idx + 1].strip()
        suffix_part = greeting_text[q_idx + 2 :].strip()
        suffix_cached = _PREGENERATED_GREETING_CACHE.get((suffix_part, validated, cfg.speaker, cfg.pace))
        if suffix_cached and q_part:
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
    if validated in {"English", "Hindi"}:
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
    return [
        f"హా {hon}.",
        "అయ్యో, అది చాలా కష్టమే కదా!",
        "Wow, super!",
        "కదా!",
        "చాలా సంతోషం!",
        "అవును, కష్టమే.",
        "అర్థమైంది.",
        "సరే.",
        "అలాగా!",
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

    # Never emit automated casual reactions when caller is annoyed, confused, or checking the line
    if any(
        w in low
        for w in (
            "చెప్పాను కదా", "చెప్పా కదా", "already చెప్పా", "ఏం చెప్పా", "నువ్వేం మాట్లాడుతున్నావ్",
            "ఏం మాట్లాడుతున్నావ్", "ఎన్ని సార్లు", "వినపడుతుందా", "audible",
        )
    ) or re.match(r"^\s*(?:hello+|హలో|హెలో)\s*[.!?।]*$", low):
        return None

    # Categorize strictly: complaints/problems first, then true info questions, then positive news/sharing
    is_problem = any(
        w in low
        for w in (
            "problem", "difficult", "issue", "hard", "slow", "delay", "time పో", "టైం పో",
            "టైం అంతా", "చెప్పడానికే", "కష్టం", "కష్టమే", "ప్రాబ్లమ్", "తప్పదు", "miss",
        )
    )
    is_question = any(
        w in low
        for w in (
            "ఎంత", "ఎలా", "ఏంటి", "ఏమిటి", "ఏమేం", "దేనికి", "ఎందుకు", "price", "cost",
            "plan", "feature", "features", "how ", "what ", "why ", "explain", "details",
            "domain", "gst", "delivery", "support", "trial", "commission",
            "క్యా", "కైసే", "क्या", "कैसे", "कितना",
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
    else:
        hon = honorific if honorific in {"sir", "madam"} else "sir"
        if is_problem:
            ordered = ["I understand, sir.", "Got it.", f"Yeah, {hon}."]
        elif is_question:
            ordered = ["Sure.", f"Yeah, {hon}.", "I'll explain."]
        elif is_business_share:
            ordered = ["Super sir.", "Oh nice.", "Right, right.", "Got it."]
        else:
            ordered = [f"Yeah, {hon}.", "Got it.", "Sure."]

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
    for fb_lang in ("Telugu", "English"):
        fb_cfg = get_unified_voice_config(language=fb_lang, voice_id=voice_id, sample_rate=22050)
        fb = _PREGENERATED_GREETING_CACHE.get((clean, fb_lang, fb_cfg.speaker, fb_cfg.pace))
        if fb:
            return list(fb), fb_cfg
    return [], cfg


def get_backchannel_pool_texts(*, language: str = "Telugu") -> List[str]:
    """Very short soft backchannels emitted mid-speech without interrupting customer turn (Telugu/English only)."""
    validated = validate_language(language)
    if validated in {"English", "Hindi"}:
        return ["Mm-hmm.", "Yeah.", "Right."]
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
    """Return natural non-repeating backchannel filler pool (Telugu & English only; never Hindi)."""
    validated = validate_language(language)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    if validated in {"English", "Hindi"}:
        h = f", {hon}" if hon in {"sir", "madam"} else ""
        return [
            f"Yes{h}.",
            f"Right{h}.",
            "I see.",
            f"Sure{h}.",
            f"Got it{h}.",
            f"Good question{h}.",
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
    """Return cached or live WS-synthesized non-repeating filler using the active UnifiedVoiceConfig live voice pipeline."""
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


async def get_or_synth_static_reply_wav_chunks(
    text: str,
    *,
    language: str = "Telugu",
    voice_id: Optional[str] = None,
    use_ws_stream: bool = True,
) -> Tuple[List[bytes], UnifiedVoiceConfig]:
    """Return cached or freshly synthesized WAV chunks for hold/outage/static phrases in unified Kavitha voice."""
    validated = validate_language(language)
    cfg = get_unified_voice_config(language=validated, voice_id=voice_id, sample_rate=22050)
    clean = (text or "").strip()
    if not clean:
        return [], cfg
    key = (clean, validated, cfg.speaker, cfg.pace)
    cached = _PREGENERATED_GREETING_CACHE.get(key)
    if cached:
        return list(cached), cfg
    chunks = await _synth_wav_chunks_cached(
        clean,
        validated=validated,
        cfg=cfg,
        use_ws_stream=use_ws_stream,
    )
    return chunks, cfg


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
    enable_preprocessing: bool = False,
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
        "SARVAM_TTS_CALL path=rest model=%s speaker=%s lang=%s lang_code=%s pace=%s pitch=%s temp=%s codec=%s enable_preprocessing=%s",
        effective_model,
        speaker,
        validated,
        lang_code,
        effective_pace,
        effective_pitch,
        effective_temp,
        output_audio_codec,
        enable_preprocessing,
    )
    logger.info(
        "SARVAM_TTS_TEXT path=rest speaker=%s chars=%d text=%r",
        speaker,
        len(clean_text),
        clean_text,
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
    media_type = (
        "audio/wav"
        if output_audio_codec == "wav"
        else ("audio/pcm" if output_audio_codec == "linear16" else "audio/mpeg")
    )
    if output_audio_codec == "wav" and len(raw_bytes) > 44:
        from app.services.telephony.call_audio_service import pcm_to_wav_bytes

        pcm_payload = trim_pcm_silence(
            raw_bytes[44:],
            sample_rate=sample_rate,
            max_head_ms=35,
            max_tail_ms=45,
            sentence_end=clean_text.endswith((".", "!", "?", "।")),
        )
        raw_bytes = pcm_to_wav_bytes(pcm_payload, sample_rate=sample_rate)
    elif output_audio_codec == "linear16" and len(raw_bytes) > 1600:
        raw_bytes = trim_pcm_silence(
            raw_bytes,
            sample_rate=sample_rate,
            max_head_ms=35,
            max_tail_ms=45,
            sentence_end=clean_text.endswith((".", "!", "?", "।")),
        )
    result = SarvamTtsResult(
        audio_bytes=raw_bytes,
        media_type=media_type,
        provider="sarvam",
        voice_id=speaker,
        sample_rate=sample_rate,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
    audit_bytes = result.audio_bytes
    audit_media = result.media_type
    if output_audio_codec == "linear16" and audit_bytes and not audit_bytes.startswith(b"RIFF"):
        from app.services.telephony.call_audio_service import pcm_to_wav_bytes

        audit_bytes = pcm_to_wav_bytes(audit_bytes, sample_rate=sample_rate)
        audit_media = "audio/wav"
    schedule_tts_stt_audit(
        audit_bytes,
        clean_text,
        language=validated,
        media_type=audit_media,
        source="rest",
        sample_rate=sample_rate,
    )
    return result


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
    min_buffer_size: int = 80,
    max_chunk_length: int = 250,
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

    min_buf = max(60, int(min_buffer_size))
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
            "enable_preprocessing": False,
            "min_buffer_size": min_buf,
            "max_chunk_length": max(150, int(max_chunk_length)),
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
                logger.info(
                    "SARVAM_TTS_TEXT path=ws_stream seg_idx=%d speaker=%s chars=%d text=%r",
                    seg_idx,
                    speaker,
                    len(clean),
                    clean,
                )
                await ws.convert(clean[:2500])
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


_TTS_STT_EQUIVALENTS: Dict[str, Tuple[str, ...]] = {
    "sir": ("సార్", "సర్", "sar", "sir"),
    "madam": ("మేడమ్", "మేడం", "madam", "mam"),
    "myshopzzy": ("మైషాప్జీ", "మైషాప్‌జీ", "మై", "షాప్జీ", "షాప్‌జీ", "shopzzy", "shopzee", "myshopzy"),
    "website": ("వెబ్సైట్", "వెబ్‌సైట్", "సైట్", "site", "web"),
    "instagram": ("ఇన్స్టాగ్రామ్", "ఇన్‌స్టాగ్రామ్", "ఇన్స్టా", "ఇన్‌స్టా", "insta"),
    "whatsapp": ("వాట్సాప్", "వాట్సప్"),
    "business": ("బిజినెస్", "వ్యాపారం"),
    "orders": ("ఆర్డర్స్", "ఆర్డర్లు", "ఆర్డర్", "order"),
    "order": ("ఆర్డర్", "ఆర్డర్స్", "ఆర్డర్లు", "orders"),
    "daily": ("డైలీ", "రోజూ", "రోజు"),
    "customers": ("కస్టమర్స్", "కస్టమర్లు", "కస్టమర్", "customer"),
    "customer": ("కస్టమర్", "కస్టమర్స్", "కస్టమర్లు", "customers"),
    "manually": ("మ్యాన్యువల్", "మాన్యువల్", "మ్యాన్యువల్గా", "manual"),
    "check": ("చెక్",),
    "coding": ("కోడింగ్",),
    "knowledge": ("నాలెడ్జ్",),
    "demo": ("డెమో",),
    "plan": ("ప్లాన్", "plans"),
    "plans": ("ప్లాన్స్", "ప్లాన్", "plan"),
    "pro": ("ప్రో",),
    "advance": ("అడ్వాన్స్",),
    "free": ("ఫ్రీ",),
    "shop": ("షాప్", "షాపు"),
    "online": ("ఆన్లైన్", "ఆన్‌లైన్"),
    "offline": ("ఆఫ్లైన్", "ఆఫ్‌లైన్"),
    "billing": ("బిల్లింగ్", "బిల్"),
    "bill": ("బిల్", "బిల్స్", "బిల్లింగ్"),
    "delivery": ("డెలివరీ",),
    "shiprocket": ("షిప్రాకెట్", "షిప్‌రాకెట్", "ship"),
    "coupons": ("కూపన్స్", "కూపన్", "coupon"),
    "discount": ("డిస్కౌంట్",),
    "codes": ("కోడ్స్", "code"),
    "commission": ("కమిషన్",),
    "account": ("అకౌంట్", "ఖాతా"),
    "bank": ("బ్యాంక్",),
    "app": ("యాప్",),
    "phone": ("ఫోన్",),
    "screen": ("స్క్రీన్",),
    "item": ("ఐటమ్", "ఐటెం"),
    "items": ("ఐటమ్స్", "ఐటెమ్స్"),
    "stock": ("స్టాక్",),
    "rate": ("రేట్", "రేటు"),
    "select": ("సెలెక్ట్",),
    "number": ("నంబర్",),
    "call": ("కాల్",),
    "help": ("హెల్ప్",),
    "setup": ("సెటప్",),
    "payment": ("పేమెంట్",),
    "pay": ("పే",),
    "rupees": ("రూపీస్", "రూపాయలు", "रुपये"),
    "two": ("టూ", "2", "రెండు"),
    "minutes": ("మినిట్స్", "నిమిషాలు"),
    "half": ("హాఫ్", "0.5", "అర"),
    "kg": ("కేజీ", "కిలో"),
    "one": ("వన్", "1", "ఒక"),
    "thousand": ("థౌజండ్",),
    "nine": ("నైన్", "9"),
    "hundred": ("హండ్రెడ్",),
    "ninety-nine": ("నైంటీనైన్", "99"),
    "ninety": ("నైంటీ",),
    "sixty-seven": ("167",),
    "super": ("సూపర్",),
    "ok": ("ఓకే", "okay"),
    "hello": ("హలో",),
    "reel": ("రీల్",),
    "enquiry": ("ఎంక్వైరీ", "ఎన్క్వైరీ"),
    "grocery": ("గ్రోసరీ", "కిరాణా"),
    "vegetables": ("వెజిటబుల్స్", "కూరగాయలు"),
    "tomatoes": ("టొమాటోస్", "టమాటాలు"),
    "courier": ("కొరియర్",),
    "parcel": ("పార్సెల్",),
    "book": ("బుక్",),
    "offers": ("ఆఫర్స్",),
    "sales": ("సేల్స్",),
    "generate": ("జనరేట్",),
}

_TTS_AUDIT_TASKS: set = set()


def _normalize_audit_token(tok: str) -> str:
    return re.sub(r"[\u200b\u200c\u200d.,!?।?!;:\"'()\[\]{}\-]", "", (tok or "").strip().lower())


def find_missing_tts_words(expected_text: str, transcribed_text: str) -> Dict[str, Any]:
    """Compare TTS input text against STT transcription and report missing/dropped words."""
    from difflib import SequenceMatcher

    _TTS_STT_EQUIVALENTS.update({
        "రెండు": ("2", "two"),
        "ఐదు": ("5", "500", "ఐదు"),
        "one": ("వన్", "1", "ఒక", "1999", "167"),
        "fifteen": ("15", "fifteen"),
        "twenty": ("25", "20", "twenty"),
        "five": ("5", "25", "500", "five"),
        "twentyfive": ("25", "twentyfive"),
        "thousand": ("థౌజండ్", "1999", "2999"),
        "nine": ("నైన్", "9", "1999", "2999"),
        "hundred": ("హండ్రెడ్", "1999", "2999"),
        "ninetynine": ("నైంటీనైన్", "99", "1999", "2999"),
        "ninety": ("నైంటీ", "1999", "2999"),
        "sixty": ("167", "67", "sixty"),
        "seven": ("7", "167", "67", "seven"),
        "sixtyseven": ("167", "sixtyseven"),
        "thank": ("థాంక్", "థాంక్యూ"),
        "you": ("యూ", "థాంక్యూ"),
        "easy": ("ఈజీ", "ఈజీగా"),
        "rupees": ("రూపీస్", "రూపాయలు", "₹"),
    })
    exp_tokens = [t for t in (_normalize_audit_token(t) for t in re.split(r"[\s\-]+", expected_text or "")) if t]
    stt_tokens = [t for t in (_normalize_audit_token(t) for t in re.split(r"[\s\-:]+", (transcribed_text or "").replace("₹", " ₹ "))) if t]
    stt_joined = " ".join(stt_tokens)

    missing: List[str] = []
    matched: List[str] = []
    for tok in exp_tokens:
        if len(tok) <= 1 and not tok.isalnum():
            continue
        aliases = {tok, *_TTS_STT_EQUIVALENTS.get(tok, ())}
        found = False
        for alias in aliases:
            al_norm = _normalize_audit_token(alias)
            if not al_norm:
                continue
            if al_norm in stt_tokens or (len(al_norm) >= 3 and al_norm in stt_joined):
                found = True
                break
            if any(SequenceMatcher(None, al_norm, st_tok).ratio() >= 0.72 for st_tok in stt_tokens):
                found = True
                break
        if found:
            matched.append(tok)
        else:
            missing.append(tok)

    return {
        "expected_words": exp_tokens,
        "transcribed_words": stt_tokens,
        "matched_count": len(matched),
        "total_words": len(exp_tokens),
        "missing_words": missing,
        "transcribed_text": transcribed_text or "",
    }


async def verify_tts_clip_with_stt(
    audio_bytes: bytes,
    expected_text: str,
    *,
    language: str = "Telugu",
    media_type: str = "audio/wav",
    source: str = "rest",
    sample_rate: int = 22050,
) -> Dict[str, Any]:
    """Run Sarvam STT on generated TTS audio, compare with input text, and log any dropped words."""
    if not audio_bytes or not (expected_text or "").strip():
        return {"missing_words": [], "transcribed_text": "", "total_words": 0}
    from app.services.sarvam_stt_service import transcribe_sarvam_audio

    stt_audio = audio_bytes
    eff_media = (media_type or "audio/wav").lower()
    if eff_media in {"audio/pcm", "audio/l16"} or (eff_media == "audio/wav" and not audio_bytes.startswith(b"RIFF")):
        from app.services.telephony.call_audio_service import pcm_to_wav_bytes

        stt_audio = pcm_to_wav_bytes(audio_bytes, sample_rate=sample_rate)
        eff_media = "audio/wav"
    codec_hint = None if ("wav" in eff_media or stt_audio.startswith(b"RIFF")) else "mp3"
    stt_res = await transcribe_sarvam_audio(
        stt_audio,
        language=language,
        input_audio_codec=codec_hint,
        allow_name_ambiguity=False,
    )
    stt_transcript = str((stt_res or {}).get("text") or (stt_res or {}).get("raw_transcript") or "")
    cmp_res = find_missing_tts_words(expected_text, stt_transcript)
    if cmp_res["missing_words"]:
        logger.warning(
            "SARVAM_TTS_MISSING_WORDS source=%s lang=%s missing=%s expected=%r stt=%r",
            source,
            language,
            cmp_res["missing_words"],
            expected_text,
            stt_transcript,
        )
    else:
        logger.info(
            "SARVAM_TTS_STT_OK source=%s lang=%s words=%d text=%r",
            source,
            language,
            cmp_res["total_words"],
            expected_text,
        )
    return cmp_res


def schedule_tts_stt_audit(
    audio_bytes: bytes,
    expected_text: str,
    *,
    language: str = "Telugu",
    media_type: str = "audio/wav",
    source: str = "rest",
    sample_rate: int = 22050,
) -> None:
    """Run Sarvam STT missing-words audit ONLY when explicitly requested via ENABLE_TTS_STT_AUDIT=1."""
    if os.getenv("ENABLE_TTS_STT_AUDIT", "").strip().lower() not in {"1", "true", "yes"}:
        return
    if os.getenv("PYTEST_CURRENT_TEST") is not None:
        return
    if not audio_bytes or not (expected_text or "").strip():
        return
    # Skip <150ms ultra-short PCM fragments and 1-2 word reactions (only full spoken lines need STT verification)
    if len(expected_text.split()) < 3:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return

    async def _run_audit() -> None:
        try:
            await verify_tts_clip_with_stt(
                audio_bytes,
                expected_text,
                language=language,
                media_type=media_type,
                source=source,
                sample_rate=sample_rate,
            )
        except Exception as exc:
            logger.debug("TTS STT audit skipped (%s)", exc.__class__.__name__)

    t = loop.create_task(_run_audit())
    _TTS_AUDIT_TASKS.add(t)
    t.add_done_callback(_TTS_AUDIT_TASKS.discard)
