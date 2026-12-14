"""Voice AI response orchestration combining intent classification, PostgreSQL + Qdrant hybrid RAG, general knowledge, memory, and Gemini 2.5 Flash."""

import asyncio
from datetime import date, datetime, time as dt_time, timedelta
import json
from pathlib import Path
import logging
import os
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple
import uuid
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings

_SALES_CLAIMS_PATH = Path(__file__).resolve().parents[2] / "sales_claims.json"
_SALES_CLAIMS_CACHE: Dict[str, Any] = {"mtime": None, "data": {}}


def load_sales_claims() -> Dict[str, Dict[str, Any]]:
    """Load backend/sales_claims.json (hot-reloaded by mtime) controlling confirmed vs unconfirmed company claims."""
    defaults: Dict[str, Dict[str, Any]] = {
        "instant_website": {"text": "website కొన్ని నిమిషాల్లోనే ready అవుతుంది", "confirmed": False},
        "no_commission": {
            "text": "MyShopzzy మీ sales మీద commission తీసుకోదు, customer payment నేరుగా మీ account కి వస్తుంది",
            "confirmed": False,
        },
        "gateway_note": {
            "text": "Payment gateway charges మాత్రం gateway బట్టి ఉండొచ్చు, మా team exact గా చెప్తారు",
            "confirmed": True,
        },
        "free_trial": {"text": "15 days free trial", "confirmed": False},
        "client_examples": {"text": "jewellery, vegetables, grocery shops కి websites చేశాం", "confirmed": False},
    }
    try:
        st = _SALES_CLAIMS_PATH.stat()
        if _SALES_CLAIMS_CACHE["mtime"] != st.st_mtime or not _SALES_CLAIMS_CACHE["data"]:
            raw = json.loads(_SALES_CLAIMS_PATH.read_text(encoding="utf-8"))
            merged = dict(defaults)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        merged[k] = {
                            "text": str(v.get("text") or defaults.get(k, {}).get("text", "")),
                            "confirmed": bool(v.get("confirmed", False)),
                        }
            _SALES_CLAIMS_CACHE["mtime"] = st.st_mtime
            _SALES_CLAIMS_CACHE["data"] = merged
        return dict(_SALES_CLAIMS_CACHE["data"])
    except Exception:
        return defaults


def _scrub_unconfirmed_claims(text: str, claims: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """Remove or neutralize any claim in sales_claims.json whose confirmed flag is False."""
    out = (text or "").strip()
    if not out:
        return ""
    cl = claims or load_sales_claims()
    if not bool((cl.get("instant_website") or {}).get("confirmed", False)):
        out = re.sub(r"కొన్ని\s*నిమిషాల్లోనే\s*ready\s*అవుతుంది", "చాలా easy గా పెట్టుకోవచ్చు", out, flags=re.IGNORECASE)
        out = re.sub(r"కొన్ని\s*నిమిషాల్లోనే", "చాలా easy గా", out, flags=re.IGNORECASE)
        out = re.sub(r"\bready\s+in\s+(?:a\s+few\s+)?minutes\b", "easy to set up", out, flags=re.IGNORECASE)
        out = re.sub(r"\bwith(?:in)?\s+(?:a\s+few\s+|some\s+)?minutes\b", "easily", out, flags=re.IGNORECASE)
    if not bool((cl.get("no_commission") or {}).get("confirmed", False)):
        out = re.sub(
            r"[^.!?।]*(?:no\s+commission|zero\s+commission|0%\s*commission|5%\s*commission|5\s+percent\s+(?:sales\s+)?commission|commission\s+తీసుకోదు|కమీషన్\s+ఉండదు|direct\s+గా\s+మీ\s+account\s+కి\s+వస్తుంది)[^.!?।]*[.!?।]?\s*",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    if not bool((cl.get("free_trial") or {}).get("confirmed", False)):
        out = re.sub(
            r"(?:with\s+(?:a\s+)?)?(?:15|fifteen)[-\s]*days?\s+free\s+trial(?:\s+with\s+up\s+to\s+25\s+product\s+listings)?",
            "",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\b(?:15|fifteen)\s*days?\s*(?:free\s*)?trial\b", "", out, flags=re.IGNORECASE)
    if not bool((cl.get("client_examples") or {}).get("confirmed", False)):
        out = re.sub(
            r"[^.!?।]*(?:20\s*[–-]\s*30\s*businesses|50\+\s*businesses|shops?\s*కి\s*websites?\s*చేశాం|websites?\s*చేశాం)[^.!?।]*[.!?।]?\s*",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    # Never claim a feature belongs specifically to a named plan unless confirmed
    out = re.sub(
        r"[^.!?।]*(?:\bin\s+(?:the\s+)?(?:pro|advance)\s+plan\b|(?:pro|advance)\s+plan\s+లో\s+(?:pos|delivery|shiprocket|excel|features?\s+ఉంటాయి)|(?:pro|advance)\s+plan[^.!?।]*(?:with\s+POS\s+billing|POS\s+billing\s+తో))[^.!?।]*[.!?।]?\s*",
        " ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out
from app.models.knowledge_document import KnowledgeDocument
from app.services.gemini_service import (
    GeminiServiceError,
    extract_json_gemini,
    generate_gemini_chat,
    stream_gemini_chat,
)
from app.services.knowledge_service import KnowledgeService
from app.services.memory_service import compact_history_turns
from app.services.rag_service import lookup_matching_customers
from app.services.settings_service import SettingsService

logger = logging.getLogger("myshopzzy.orchestrator")
_ORIG_STREAM_GEMINI = stream_gemini_chat
_ORIG_GEN_GEMINI = generate_gemini_chat

SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "English": {
        "bcp47": "en-IN",
        "tts_voice": settings.SARVAM_TTS_SPEAKER_EN,
        "instruction": (
            "Respond concisely and warmly in simple Indian English, the way a friendly sales consultant from a Hyderabad office speaks on a phone call."
        ),
    },
    "Telugu": {
        "bcp47": "te-IN",
        "tts_voice": settings.SARVAM_TTS_SPEAKER_TE,
        "instruction": (
            "Respond in natural spoken Hyderabad Tenglish: simple everyday spoken Telugu sentences (తెలుగు script) keeping common English business words "
            "(shop, business, online, website, order, customer, stock, delivery, billing, plan, demo, price, call, free, minute, Instagram, WhatsApp, products, store, dashboard, MyShopzzy, Tarun, sir, madam) "
            "in English Latin script—never translate them and never use bookish, news-reader, or textbook Telugu. Never say 'నమస్కారం అండి' or 'website visitor'."
        ),
    },
    "Hindi": {
        "bcp47": "hi-IN",
        "tts_voice": settings.SARVAM_TTS_SPEAKER_HI,
        "instruction": "Respond concisely and warmly in conversational Hindi or Hinglish (हिन्दी Devanagari with natural English business words like website, order, plan, demo).",
    },
}

_CODE_TO_LANGUAGE: Dict[str, str] = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
}

_GENERIC_CALLER_NAMES = {
    "",
    "web visitor",
    "web voice visitor",
    "website visitor",
    "myshopzzy admin",
    "heits admin",
    "admin",
    "visitor",
    "customer",
    "user",
    "caller",
    "guest",
}

TENGLISH_UNCLEAR_SPEECH_PROMPT = "సారీ sir, సరిగ్గా వినపడలేదు. ఒక్కసారి మళ్ళీ చెప్తారా?"
TENGLISH_SILENCE_CHECK_PROMPT = "హలో? వినపడుతుందా sir?"

_FEMALE_HONORIFIC_RE = re.compile(
    r"(?:gender\s*[:=]\s*female|\bfemale\b|\bwoman\b|\blady\b|\bmadam\b|\bma'?am\b|\bmrs\.?\b|\bms\.?\b|\bsmt\.?\b|\bmiss\b|మేడమ్|మహిళ|महिला|मैडम)",
    re.IGNORECASE,
)
_UNSURE_HONORIFIC_RE = re.compile(
    r"(?:gender\s*[:=]\s*(?:unsure|unknown|other|neutral)|honorific\s*[:=]\s*అండి|\bunsure\b)",
    re.IGNORECASE,
)


def resolve_customer_honorific(
    *,
    customer: Optional[Any] = None,
    customer_name: Optional[str] = None,
    customer_gender: Optional[str] = None,
    honorific_override: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    query: str = "",
) -> str:
    """Return 'madam' if female-marked, 'అండి' if unsure, or 'sir' by default."""
    if honorific_override in {"sir", "madam", "అండి"}:
        return str(honorific_override)

    raw_gender = (customer_gender or getattr(customer, "gender", None) or "").strip().lower()
    if raw_gender in {"female", "f", "woman", "lady", "madam"}:
        return "madam"
    if raw_gender in {"unsure", "unknown", "other", "neutral"}:
        return "అండి"
    if raw_gender in {"male", "m", "man", "sir"}:
        return "sir"

    cust_meta = " ".join(
        str(getattr(customer, attr, "") or "")
        for attr in ("name", "additional_notes", "enquiry_category", "business_requirements", "previous_summary")
        if customer is not None
    )
    if _FEMALE_HONORIFIC_RE.search(cust_meta) or (
        customer_name and re.match(r"^\s*(?:mrs|ms|smt|miss|madam)\.?\b", customer_name, re.IGNORECASE)
    ):
        return "madam"
    if _UNSURE_HONORIFIC_RE.search(cust_meta):
        return "అండి"

    cust_speech = [query or ""]
    for msg in history or []:
        if str(msg.get("role", "")).lower() in {"user", "customer"}:
            cust_speech.append(str(msg.get("content") or ""))
    joined_speech = " ".join(cust_speech)
    if _FEMALE_HONORIFIC_RE.search(joined_speech):
        return "madam"
    return "sir"


def get_silence_check_prompt(language: str = "Telugu", honorific: str = "sir") -> str:
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    if language == "Telugu":
        return f"హలో? వినపడుతుందా {hon}?"
    if language == "Hindi":
        hi_hon = hon if hon in {"sir", "madam"} else "जी"
        return f"हैलो? क्या मेरी आवाज़ आ रही है {hi_hon}?"
    en_hon = f", {hon}" if hon in {"sir", "madam"} else ""
    return f"Hello? Can you hear me{en_hon}?"


def _extract_clean_customer_name(customer_name: Optional[str]) -> Optional[str]:
    clean = re.sub(r"\s+", " ", (customer_name or "").strip())
    if not clean or clean.lower() in _GENERIC_CALLER_NAMES:
        return None
    if "@" in clean:
        return None
    if any(tok in clean.lower() for tok in ("website visitor", "web visitor", "web voice visitor")):
        return None
    return clean.split(" ")[0] if len(clean) > 22 else clean


def build_initial_greeting(
    *,
    language: str = "Telugu",
    call_direction: str = "inbound",
    customer_name: Optional[str] = None,
    honorific: Optional[str] = None,
    customer: Optional[Any] = None,
    customer_gender: Optional[str] = None,
) -> str:
    """Step 1 – Instagram Reel/Ad Enquiry Opening: Fixed natural opening line in Tenglish/English/Hindi."""
    lang = language if language in SUPPORTED_LANGUAGES else "Telugu"
    hon = resolve_customer_honorific(
        customer=customer,
        customer_name=customer_name or (getattr(customer, "name", None) if customer is not None else None),
        customer_gender=customer_gender,
        honorific_override=honorific,
    )
    en_hon_comma = f" {hon}," if hon in {"sir", "madam"} else ","
    en_q_hon = f", {hon}" if hon in {"sir", "madam"} else ""
    hi_hon_comma = f" {hon}," if hon in {"sir", "madam"} else " जी,"

    if lang == "Telugu":
        return f"Hello {hon}, నేను MyShopzzy నుంచి Tarun మాట్లాడుతున్నా. మీరు మా Instagram reel చూసి e-commerce website కోసం enquiry చేశారు కదా {hon}?"
    if lang == "Hindi":
        return f"Hello{hi_hon_comma} मैं MyShopzzy से Tarun बोल रहा हूँ। आपने हमारी Instagram reel देखकर e-commerce website के लिए enquiry की थी ना?"
    return f"Hello{en_hon_comma} this is Tarun calling from MyShopzzy. You enquired about an e-commerce website after watching our Instagram reel, right{en_q_hon}?"


GREETING_TEXTS: Dict[str, str] = {
    "English": "Hello sir, this is Tarun calling from MyShopzzy. You enquired about an e-commerce website after watching our Instagram reel, right, sir?",
    "Telugu": "Hello sir, నేను MyShopzzy నుంచి Tarun మాట్లాడుతున్నా. మీరు మా Instagram reel చూసి e-commerce website కోసం enquiry చేశారు కదా sir?",
    "Hindi": "Hello sir, मैं MyShopzzy से Tarun बोल रहा हूँ। आपने हमारी Instagram reel देखकर e-commerce website के लिए enquiry की थी ना?",
}

OUTBOUND_GREETING_TEXTS: Dict[str, str] = dict(GREETING_TEXTS)

_LANGUAGE_SWITCH_HINTS = {
    "telugu": "Telugu",
    "తెలుగు": "Telugu",
    "hindi": "Hindi",
    "हिन्दी": "Hindi",
    "हिंदी": "Hindi",
    "english": "English",
}

_TENGLISH_MARKERS = {
    "nenu",
    "mee",
    "mi",
    "meeku",
    "naku",
    "naaku",
    "maaku",
    "gurinchi",
    "gurinchi?",
    "cheppandi",
    "cheyyandi",
    "cheyandi",
    "kavali",
    "kaavali",
    "enti",
    "yenti",
    "emiti",
    "konchem",
    "koncham",
    "ela",
    "ikkada",
    "ekkada",
    "unna",
    "undi",
    "undhi",
    "ledu",
    "ledhu",
    "gaaru",
    "garu",
    "mariyu",
    "telugu",
    "cheppu",
    "ivvandi",
    "avunu",
    "avnu",
    "evaru",
    "evvaru",
    "nunchi",
    "unnanu",
    "tarvata",
    "tharvata",
    "repu",
    "sare",
    "andi",
    "parledu",
    "thappakunda",
    "tappakunda",
}

_HINGLISH_MARKERS = {
    "kya",
    "kaise",
    "batao",
    "bataiye",
    "chahiye",
    "mujhe",
    "mera",
    "meri",
    "aapka",
    "aapki",
    "humko",
    "dijiye",
    "samjhaiye",
    "baat",
}


class VoiceOrchestratorError(Exception):
    """Structured error raised for unsupported languages or LLM API failures."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: Optional[int] = None,
        request_id: Optional[str] = None,
        model: Optional[str] = None,
        failure_reason: Optional[str] = None,
        latency_ms: Optional[float] = None,
        fallback_text: Optional[str] = None,
        language: Optional[str] = None,
    ) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        self.request_id = request_id
        self.model = model
        self.failure_reason = failure_reason or code.lower()
        self.latency_ms = latency_ms
        self.fallback_text = fallback_text
        self.language = language
        super().__init__(message)


def build_gemini_unavailable_fallback(
    *,
    language: str = "Telugu",
    honorific: str = "sir",
    code: str = "GEMINI_SERVER_ERROR",
    call_state: Optional[Dict[str, Any]] = None,
) -> str:
    """Return a truthful, call-state-aware fallback in the caller's active language when Gemini is unavailable."""
    active_lang = (call_state or {}).get("call_language") or language or "Telugu"
    demo_status = str((call_state or {}).get("demo_status") or "not_offered")
    demo_dt = str((call_state or {}).get("demo_datetime") or "").strip()
    logger.warning(
        "VOICE_FALLBACK_USED reason=gemini_unavailable code=%s lang=%s demo_status=%s",
        code,
        active_lang,
        demo_status,
    )
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    en_hon = f" {hon}," if hon in {"sir", "madam"} else ","
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    if demo_status == "booked" and demo_dt:
        if active_lang == "Telugu":
            return f"సరే {hon}, మీ demo {demo_dt} కి confirm అయ్యింది. నేనే అప్పుడు call చేస్తాను."
        if active_lang == "Hindi":
            return f"ठीक है {hi_hon}, आपका demo {demo_dt} के लिए confirm हो गया है।"
        return f"Alright{en_hon} your demo is already confirmed for {demo_dt}."
    if demo_status == "accepted":
        if active_lang == "Telugu":
            return f"తప్పకుండా {hon}, మీకు ఏ రోజు, ఏ time convenient గా ఉంటుందో చెప్పండి."
        if active_lang == "Hindi":
            return f"बिल्कुल {hi_hon}, बताइए किस दिन और किस time पर call करूं?"
        return f"Sure{en_hon} please tell me which day and time works best for you."
    is_perm = code in {
        "INVALID_GEMINI_API_KEY",
        "GEMINI_PERMISSION_DENIED",
        "GEMINI_API_KEY_MISSING",
        "GEMINI_QUOTA_EXCEEDED",
        "GEMINI_INVALID_REQUEST",
    }
    if active_lang == "Telugu":
        if is_perm:
            return f"Sorry {hon}, ఇప్పుడు చిన్న system issue ఉంది. కావాలంటే మా MyShopzzy team నుంచి callback arrange చేయొచ్చా?"
        return f"Sorry {hon}, చిన్న connection delay వస్తోంది. ఒక్కసారి మళ్ళీ చెప్పండి, లేదా మా MyShopzzy team నుంచి callback arrange చేయొచ్చా?"
    if active_lang == "Hindi":
        return f"Sorry {hi_hon}, अभी थोड़ा connection delay है। क्या मैं आपके लिए हमारी MyShopzzy team से callback arrange कर दूँ?"
    return f"Sorry{en_hon} I am having a brief technical issue connecting right now. Would you like a quick callback from our MyShopzzy team?"


def detect_script_language(text: Optional[str], default: str = "English") -> str:
    """Detect Telugu, Devanagari (Hindi), or Latin (English) script from Unicode ranges."""
    sample = text or ""
    te_count = sum(1 for ch in sample if 0x0C00 <= ord(ch) <= 0x0C7F)
    hi_count = sum(1 for ch in sample if 0x0900 <= ord(ch) <= 0x097F)
    if te_count > 0 and te_count >= hi_count:
        return "Telugu"
    if hi_count > 0:
        return "Hindi"
    if any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in sample):
        return "English"
    return default


def validate_language(language: Optional[str], *, allow_auto: bool = False) -> str:
    """Ensure requested language is English, Telugu, Hindi (or Auto when allowed)."""
    target = (language or "English").strip()
    if allow_auto and target.lower() == "auto":
        return "Auto"
    if target not in SUPPORTED_LANGUAGES:
        supported_list = ", ".join(SUPPORTED_LANGUAGES.keys())
        extra = ", or Auto" if allow_auto else ""
        raise VoiceOrchestratorError(
            code="UNSUPPORTED_LANGUAGE",
            message=f"Unsupported language '{target}'. Supported languages: {supported_list}{extra}.",
        )
    return target


def resolve_effective_language(
    requested_language: Optional[str],
    *,
    text_sample: Optional[str] = None,
    detected_code: Optional[str] = None,
    fallback_language: str = "English",
) -> str:
    """Resolve concrete English/Telugu/Hindi language from manual choice or Auto detection."""
    validated = validate_language(requested_language, allow_auto=True)
    if validated != "Auto":
        return validated

    if text_sample:
        script_lang = detect_script_language(text_sample, default="")
        if script_lang in {"Telugu", "Hindi"}:
            return script_lang

    if detected_code:
        short = detected_code.strip().lower().split("-")[0].split("_")[0]
        if short in _CODE_TO_LANGUAGE:
            return _CODE_TO_LANGUAGE[short]

    if text_sample:
        script_lang = detect_script_language(text_sample, default="")
        if script_lang == "English":
            return "English"

    if fallback_language in SUPPORTED_LANGUAGES:
        return fallback_language
    return "English"


def detect_language_switch(text: Optional[str]) -> Optional[str]:
    """Detect explicit caller request to switch conversation language."""
    lower = (text or "").lower()
    if any(
        w in lower
        for w in (
            "speak in",
            "switch to",
            "talk in",
            "change language",
            "reply in",
            "respond in",
            "lo cheppandi",
            "lo maatlad",
            "మాట్లాడు",
            "మాట్లాడండి",
            "చెప్పండి",
            "mein baat",
            "बात",
        )
    ):
        for hint, lang in _LANGUAGE_SWITCH_HINTS.items():
            if hint in lower:
                return lang
    return None


def analyze_multilingual_turn(
    text: Optional[str],
    requested_language: Optional[str] = "English",
    *,
    detected_code: Optional[str] = None,
    fallback_language: str = "English",
) -> Dict[str, Any]:
    """Resolve effective response language and code-mixed comprehension hints in <1ms without translation latency."""
    sample = (text or "").strip()
    validated = validate_language(requested_language, allow_auto=True)
    explicit_switch = detect_language_switch(sample)

    te_words = [
        tok for tok in re.split(r"\s+", sample) if any(0x0C00 <= ord(c) <= 0x0C7F for c in tok)
    ]
    hi_words = [
        tok for tok in re.split(r"\s+", sample) if any(0x0900 <= ord(c) <= 0x097F for c in tok)
    ]
    latin_tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]+", sample)]
    total_words = max(1, len(re.findall(r"[^\s]+", sample)))

    tenglish_hits = [tok for tok in latin_tokens if tok in _TENGLISH_MARKERS]
    hinglish_hits = [tok for tok in latin_tokens if tok in _HINGLISH_MARKERS]
    has_telugu_mix = bool(te_words or tenglish_hits)
    has_hindi_mix = bool(hi_words or hinglish_hits)
    short_code = (detected_code or "").strip().lower().split("-")[0].split("_")[0]

    if explicit_switch in SUPPORTED_LANGUAGES:
        return {
            "response_language": explicit_switch,
            "bcp47": SUPPORTED_LANGUAGES[explicit_switch]["bcp47"],
            "is_mixed": has_telugu_mix or has_hindi_mix,
            "code_mix_style": f"switched_{explicit_switch.lower()}",
            "code_mix_instruction": (
                f"The caller asked to continue in {explicit_switch}. Switch smoothly and respond naturally in {explicit_switch}."
            ),
        }

    if validated == "Auto":
        resolved = resolve_effective_language(
            "Auto",
            text_sample=sample,
            detected_code=detected_code,
            fallback_language=fallback_language,
        )
        if not te_words and not hi_words and short_code not in {"te", "hi"}:
            if len(tenglish_hits) >= 2:
                resolved = "Telugu"
            elif len(hinglish_hits) >= 2:
                resolved = "Hindi"
            elif _SHORT_ACK_ONLY_RE.match(sample) and fallback_language in SUPPORTED_LANGUAGES:
                resolved = fallback_language
        elif fallback_language == "Telugu" and not hi_words and short_code != "hi":
            # Keep short English social acks/thanks/booking phrases in Tenglish, while allowing full English questions
            # (e.g. 'Who developed Java?') to switch smoothly to English.
            low_sample = sample.lower()
            is_short_social = bool(_SHORT_ACK_ONLY_RE.match(sample)) or (
                not re.search(r"\b(?:who|what|when|where|why|how|which|explain|tell\s+me)\b", low_sample)
                and any(k in low_sample for k in ("thank", "ok", "yes", "sure", "pro plan", "advance plan", "demo", "arrange", "morning", "evening"))
            )
            if not te_words and not tenglish_hits and latin_tokens and not is_short_social and short_code == "en":
                resolved = "English"
        hint = ""
        if resolved == "Telugu":
            hint = (
                "TENGLISH RULE: Reply in friendly Hyderabad spoken Telugu (తెలుగు script), keeping common English words "
                "(shop, business, online, website, order, customer, stock, delivery, billing, plan, demo, price, call, free, minute, Instagram, WhatsApp, products, store, dashboard) "
                "in Latin English script—never translate them and never use bookish Telugu."
            )
        elif resolved == "Hindi" and latin_tokens:
            hint = (
                "The caller used mixed Hindi and English speech. Reply concisely in conversational Hindi/Hinglish, "
                "keeping English business words (website, store, order, plan, demo) natural."
            )
        elif resolved == "English" and fallback_language == "Telugu":
            hint = (
                "The caller replied in English. Follow them smoothly in simple, friendly Indian English for the rest of the call."
            )
        elif has_telugu_mix or has_hindi_mix:
            hint = "Understand the mixed-language words seamlessly without asking the customer to translate or repeat."
        return {
            "response_language": resolved,
            "bcp47": SUPPORTED_LANGUAGES[resolved]["bcp47"],
            "is_mixed": (has_telugu_mix or has_hindi_mix) and bool(latin_tokens),
            "code_mix_style": "auto_mixed" if (has_telugu_mix or has_hindi_mix) else resolved.lower(),
            "code_mix_instruction": hint,
        }

    if validated == "English":
        te_weight = len(te_words) + len(tenglish_hits)
        hi_weight = len(hi_words) + len(hinglish_hits)
        if te_weight > 0 and te_weight >= hi_weight:
            telugu_dominant = (
                len(te_words) >= 3
                or te_weight >= 3
                or (te_weight >= 2 and (te_weight / total_words) >= 0.35)
                or (short_code == "te" and len(te_words) >= 2)
            )
            if telugu_dominant:
                return {
                    "response_language": "Telugu",
                    "bcp47": SUPPORTED_LANGUAGES["Telugu"]["bcp47"],
                    "is_mixed": True,
                    "code_mix_style": "mixed_telugu_english",
                    "code_mix_instruction": (
                        "CODE-MIXED SPEECH RULE: The customer spoke naturally in mixed English and Telugu "
                        "(keeping English domain words alongside Telugu words). Understand both languages completely "
                        "without requiring translation, and respond warmly and concisely in natural conversational Telugu "
                        "(తెలుగు script, keeping English names, brands like MyShopzzy, and e-commerce terms natural)."
                    ),
                }
            return {
                "response_language": "English",
                "bcp47": SUPPORTED_LANGUAGES["English"]["bcp47"],
                "is_mixed": True,
                "code_mix_style": "english_with_telugu_phrases",
                "code_mix_instruction": (
                    "CODE-MIXED SPEECH RULE: The customer spoke English mixed with Telugu phrases "
                    "(such as gurinchi=about, konchem=a little, cheppandi/cheyyandi=please explain/do, kavali=want, enti=what, nenu=I, mee=your). "
                    "Understand the full mixed meaning seamlessly and respond naturally in clear, polite English without asking them to repeat or translate."
                ),
            }

        if hi_weight > 0:
            hindi_dominant = len(hi_words) >= 3 or hi_weight >= 3 or (hi_weight >= 2 and (hi_weight / total_words) >= 0.35)
            if hindi_dominant:
                return {
                    "response_language": "Hindi",
                    "bcp47": SUPPORTED_LANGUAGES["Hindi"]["bcp47"],
                    "is_mixed": True,
                    "code_mix_style": "mixed_hindi_english",
                    "code_mix_instruction": (
                        "CODE-MIXED SPEECH RULE: The customer spoke in mixed Hindi and English. Understand all words seamlessly "
                        "and reply warmly and concisely in conversational Hindi (keeping English brand/technical terms natural)."
                    ),
                }
            return {
                "response_language": "English",
                "bcp47": SUPPORTED_LANGUAGES["English"]["bcp47"],
                "is_mixed": True,
                "code_mix_style": "english_with_hindi_phrases",
                "code_mix_instruction": (
                    "CODE-MIXED SPEECH RULE: The customer mixed Hindi conversational words into English. Understand the complete meaning "
                    "directly and reply naturally in clear conversational English."
                ),
            }

        return {
            "response_language": "English",
            "bcp47": SUPPORTED_LANGUAGES["English"]["bcp47"],
            "is_mixed": False,
            "code_mix_style": "english",
            "code_mix_instruction": "",
        }

    # Explicit Telugu or Hindi selected
    hint = (
        f"Understand any English brand names, technical words, or code-mixed terms alongside {validated} naturally "
        f"and reply concisely in conversational {validated}."
    )
    return {
        "response_language": validated,
        "bcp47": SUPPORTED_LANGUAGES[validated]["bcp47"],
        "is_mixed": bool(latin_tokens),
        "code_mix_style": f"{validated.lower()}_mixed" if latin_tokens else validated.lower(),
        "code_mix_instruction": hint,
    }


def get_llm_status() -> Dict[str, Any]:
    """Report Google Gemini 2.5 Flash configuration without exposing API keys."""
    configured = bool((settings.GEMINI_API_KEY or "").strip())
    return {
        "configured": configured,
        "provider": "gemini" if configured else "rag_grounded_local",
        "model": settings.GEMINI_MODEL or "gemini-2.5-flash",
        "local": False,
    }


_HUMAN_TRANSFER_PHRASES = (
    "human",
    "live agent",
    "support agent",
    "real person",
    "representative",
    "talk to someone",
    "speak to someone",
    "speak with someone",
    "speak to a person",
    "speak with a human",
    "talk to a human",
    "talk to sales",
    "speak with sales",
    "sales team",
    "call me back",
    "callback",
    "arrange a callback",
    "book a demo",
    "schedule a demo",
    "live demo",
    "custom pricing",
    "transfer me",
    "connect me to",
    "escalate",
    "supervisor",
    "manager",
    "customer care agent",
    "మనిషి",
    "ఏజెంట్",
    "మాట్లాడాలి",
    "ఇంకో వ్యక్తి",
    "డెమో",
    "కాల్ బ్యాక్",
    "इंसान",
    "एजेंट",
    "बात करनी है",
    "मैनेजर",
    "अधिकारी",
    "डेमो",
    "कॉल बैक",
)

_GREETING_EXACT = {
    "hi",
    "hello",
    "hey",
    "hey there",
    "hi there",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "thank you very much",
    "ok",
    "okay",
    "namaste",
    "నమస్కారం",
    "నమస్తే",
    "హాయ్",
    "హలో",
    "ధన్యవాదాలు",
    "नमस्ते",
    "नमस्कार",
    "हेलो",
    "धन्यवाद",
    "शुक्रिया",
}

_GREETING_PREFIXES = (
    "hi ",
    "hello ",
    "hey ",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "who are you",
    "what is your name",
    "how can you help",
    "నమస్కారం",
    "नमस्ते",
)

_COMPANY_ANCHORS = (
    "myshopzzy",
    "shopzzy",
    "my shop z",
    "my shop zzy",
    "my shop g",
    "మై షాప్ జీ",
    "माय शॉप ज़ी",
    "our company",
    "your company",
    "mee company",
    "mi company",
    "me company",
    "company gurinchi",
    "platform",
    "this company",
    "the company",
    "company info",
    "company details",
    "online store",
    "storefront",
    "website",
    "ecommerce",
    "e-commerce",
    "plan",
    "plans",
    "pro plan",
    "advance plan",
    "international plan",
    "pricing",
    "price",
    "cost",
    "subscription",
    "yearly",
    "annual",
    "free trial",
    "trial",
    "domain",
    "commission",
    "1999",
    "1,999",
    "2999",
    "2,999",
    "9599",
    "9,599",
    "pos",
    "point of sale",
    "sku",
    "variant",
    "variants",
    "category",
    "categories",
    "product",
    "products",
    "catalog",
    "inventory",
    "bulk upload",
    "excel",
    "order",
    "orders",
    "abandoned",
    "shiprocket",
    "shipmozo",
    "shipping",
    "delivery",
    "deliver",
    "tracking",
    "upi",
    "cod",
    "pay later",
    "gst",
    "seo",
    "theme",
    "banner",
    "hello bar",
    "testimonial",
    "coupon",
    "employee",
    "staff",
    "accounts",
    "expense",
    "reports",
    "visitor",
    "instagram",
    "whatsapp",
    "guarantee",
    "refund",
    "migrate",
    "migration",
    "international",
    "currency",
    "usd",
    "inr",
    "shopzzysupport",
    "7396298533",
    "business",
    "shop",
    "store",
    "boutique",
    "jewellery",
    "jewelry",
    "clothing",
    "fashion",
    "footwear",
    "cosmetics",
    "grocery",
    "electronics",
    "furniture",
    "sell online",
    "selling",
    "బిజినెస్",
    "వ్యాపారం",
    "ధర",
    "ప్లాన్",
    "షాపు",
    "స్టోర్",
    "ఆర్డర్",
    "డెలివరీ",
    "ప్రొడక్ట్",
    "ప్రొడక్ట్స్",
    "వస్తువులు",
    "వెబ్సైట్",
    "వెబ్‌సైట్",
    "బిల్లింగ్",
    "ఫీచర్స్",
    "ఫీచర్లు",
    "ప్రైస్",
    "రేటు",
    "ధర ఎంత",
    "పనిచేస్తుంది",
    "యాడ్ చేయాలి",
    "కూరగాయలు",
    "వెజిటబుల్",
    "వెజిటేబుల్స్",
    "బట్టలు",
    "కిరాణా",
    "pos",
    "बिलिंग",
    "डिलीवरी",
    "फीचर्स",
    "प्राइस",
    "बिज़नेस",
    "व्यापार",
    "दुकान",
    "स्टोर",
    "कीमत",
    "प्लान",
    "ऑर्डर",
    "प्रोडक्ट",
)

_EXPLAIN_PARTS_ORDER = (
    ("website", "online website & product catalog (up to ten images per product, bulk Excel upload, categories, themes)"),
    ("orders_delivery", "orders, WhatsApp & shipping delivery (Shiprocket and Shipmozo tracking, abandoned order follow-up, coupons)"),
    ("pos_billing", "in-shop POS billing & management (cash, card, UPI, GST invoices, stock sync, accounts & employee permissions)"),
    ("plans", "annual subscription plans (Pro one thousand nine hundred ninety-nine per year, Advance two thousand nine hundred ninety-nine per year, International nine thousand five hundred ninety-nine per year)"),
)

_EXPLAIN_MODE_RE = re.compile(
    r"(?:\?|explain|details|features?|how\s+does|how\s+to|how\s+will|how\s+can|what\s+is|what\s+are|why\s+|difference|compare|"
    r"pricing|price|cost|plans?|pos\b|delivery|shipping|shiprocket|shipmozo|bulk|excel|category|categories|"
    r"variant|variants|coupon|abandoned|employee|gst|upi|billing|"
    r"ఎలా|పనిచేస్తుంది|ఫీచర్స్|ఫీచర్లు|ఏంటి|ఏమిటి|ఎంత|ధర|రేటు|చెప్పండి|చెప్పు|ఎందుకు|వస్తుంది|యాడ్|పెట్టాలి|డెలివరీ|బిల్లింగ్|అవుతుంది|"
    r"कैसे|क्या\s+है|क्या\s+मिलेगा|कितना|बताइए|समझाइए|डिटेल्स|फीचर्स|डिलीवरी|बिलिंग|क्यों)",
    re.IGNORECASE,
)

_BROAD_OVERVIEW_RE = re.compile(
    r"(?:complete\s*గా|మొత్తం\s*(?:చెప్ప|explain)|all\s+features?|everything|anni\s+features|full\s+details|పూర్తిగా|सब\s+कुछ|सारे\s+फीचर्स)",
    re.IGNORECASE,
)

_GENERIC_FOLLOWUP_RE = re.compile(
    r"(?:ఇంకా|ఇంకేమైనా)\s*(?:ఏమైనా\s*)?(?:details|డౌట్స్|doubts|సందేహాలు|వివరాలు)?\s*(?:కావాలా|ఉన్నాయా)[^.!?।]*[.!?।]?|"
    r"ఈలోపు\s+ఏమైనా\s+(?:doubts|questions)\s+ఉన్నాయా[^.!?।]*[.!?।]?|"
    r"\b(?:want\s+more\s+details|would\s+you\s+like\s+more\s+details|anything\s+else|any\s+(?:other|more)\s+questions?)\b[^.!?।]*[.!?।]?|"
    r"और\s*(?:कोई\s*)?(?:details|जानकारी|सवाल)\s*(?:चाहिए|हैं)[^.!?।]*[.!?।]?",
    re.IGNORECASE,
)

_LEADING_REACTION_RE = re.compile(
    r"^\s*(?:హా|అవును|అవునా|ఓకే|సరే(?:\s+సరే)?|ఓ,?\s*అలాగా|అర్థమైంది|చాలా\s+బాగుంది|మంచి\s+question|"
    r"super|great|oh\s+nice|nice(?:\s+to\s+\w+)?|sure|okay|ok|yes|yeah|right|i\s+see|got\s+it|good\s+question|"
    r"हाँ|जी\s+बिल्कुल|अच्छा|ठीक\s+है|समझ\s+गया|अच्छा\s+सवाल\s+है)"
    r"(?:[\s,]*(?:sir|madam|అండి|జీ|जी))?\s*[!.,।]*\s*",
    re.IGNORECASE,
)

_REACTION_EXTRACT_RE = re.compile(
    r"^\s*((?:హా|అవును|అవునా|ఓకే|సరే(?:\s+సరే)?|ఓ,?\s*అలాగా|అర్థమైంది|చాలా\s+బాగుంది|మంచి\s+question|"
    r"super|great|oh\s+nice|nice|sure|okay|ok|yes|yeah|right|i\s+see|got\s+it|"
    r"हाँ|जी\s+बिल्कुल|अच्छा|ठीक\s+है|समझ\s+गया)(?:[\s,]+(?:sir|madam|అండి))?)",
    re.IGNORECASE,
)


def _expand_voice_search_query(clean_query: str) -> str:
    """Enrich short Tenglish/Telugu/Hindi queries with canonical MyShopzzy KB keywords for exact chunk recall."""
    q = (clean_query or "").strip()
    low = q.lower()
    extras: List[str] = []

    is_price_obj = any(k in low for k in ("too high", "expensive", "ఎక్కువ", "మెహంగా"))
    if (
        any(k in low for k in ("price", "pricing", "cost", "rate", "ధర", "రేటు", "ఎంత", "ప్రైస్", "कीमत", "कितना", "plan", "plans"))
        and not is_price_obj
    ):
        extras.append("annual subscription plans overview pro 1999 advance 2999 international 9599")

    if any(k in low for k in ("delivery", "డెలివరీ", "shipping", "dispatch", "courier", "కొరియర్", "tracking", "shiprocket", "shipmozo", "डिलीवरी")):
        extras.append("order management shipping integrations shiprocket shipmozo order tracking delivery")

    if any(k in low for k in ("product", "products", "add", "upload", "excel", "bulk", "images", "variant", "ప్రొడక్ట్", "వస్తువులు", "యాడ్")):
        extras.append("product management variants sizes weights 10 images bulk excel upload categories")

    if any(k in low for k in ("vegetable", "vegetables", "కూరగాయలు", "వెజిటబుల్", "grocery", "kirana", "కిరాణా", "fruits")):
        extras.append("grocery vegetable weights variants 500g 1kg order management pos")

    if any(k in low for k in ("pos", "billing", "బిల్లింగ్", "invoice", "बिलिंग")):
        extras.append("pos point of sale offline billing cash card upi gst")

    if any(k in low for k in ("instagram", "facebook", "social")) and any(k in low for k in ("website", "వెబ్సైట్", "ఎందుకు", "why", "store")):
        extras.append("instagram selling object website direct orders visitor lead collection")

    if any(k in low for k in ("all features", "complete", "everything", "మొత్తం", "పూర్తిగా")):
        extras.append("website design order management shipping pos billing plans")

    if not extras:
        return q
    return f"{q} {' '.join(extras)}"


def classify_response_mode(
    query: str,
    intent_route: str,
    *,
    is_short_ack: bool,
) -> str:
    """Choose 'short' (default discovery/acks) or 'explain' (3-4 concrete KB sentences) in code."""
    clean = (query or "").strip()
    if is_short_ack or intent_route in {"greeting", "polite_decline", "polite_busy", "ai_identity", "unknown_company_info"}:
        return "short"
    if _EXPLAIN_MODE_RE.search(clean) or _BROAD_OVERVIEW_RE.search(clean):
        return "explain"
    if any(k in clean.lower() for k in ("కంటే", "easy గా", "easyగా", "ఎలా ఉంటుంది", "how does", "difference")):
        return "explain"
    if intent_route in {"company_specific", "follow_up_company", "mixed", "human_transfer"} and len(clean.split()) >= 3:
        return "explain"
    return "short"


def strip_leading_reaction(text: str) -> str:
    """Remove a leading reaction word/clause so live TTS never doubles an already-played filler."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    stripped = _LEADING_REACTION_RE.sub("", clean, count=1).strip()
    if not stripped:
        return clean
    if stripped and stripped[0].islower():
        stripped = stripped[0].upper() + stripped[1:]
    return stripped


def _strip_generic_followups(text: str, *, allow_closing: bool = False) -> str:
    """Strip banned generic closing lines ('ఇంకా ఏమైనా కావాలా', 'anything else') mid-call."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean or allow_closing:
        return clean
    scrubbed = _GENERIC_FOLLOWUP_RE.sub("", clean)
    scrubbed = re.sub(r"\s{2,}", " ", scrubbed).strip(" ,")
    return scrubbed or clean


def _normalize_question_key(q_text: str) -> str:
    low = re.sub(r"[^a-z0-9\u0900-\u097F\u0C00-\u0C7F]+", " ", (q_text or "").lower()).strip()
    return " ".join(low.split()[:8])


def remove_repeated_turn_phrases(
    text: str,
    call_memory: Optional[Dict[str, Any]],
    *,
    filler_played: bool = False,
    allow_closing: bool = False,
    preserve_suffix: Optional[str] = None,
) -> str:
    """Enforce zero double reactions after filler and avoid repeating call reactions or questions."""
    out = _strip_generic_followups(text, allow_closing=allow_closing)
    if not out:
        return ""
    if filler_played:
        out = strip_leading_reaction(out)
    elif call_memory:
        used_rx = {str(x).strip().lower() for x in (call_memory.get("used_reactions") or []) if x}
        m_rx = _REACTION_EXTRACT_RE.match(out)
        if m_rx:
            opener_norm = re.sub(r"\b(?:sir|madam|అండి)\b", "", m_rx.group(1), flags=re.IGNORECASE).strip().lower()
            if opener_norm and any(opener_norm in prev or prev in opener_norm for prev in used_rx):
                candidate = strip_leading_reaction(out)
                if candidate and len(candidate.split()) >= 4:
                    out = candidate

    if call_memory and not allow_closing:
        cust_tag_base = str(call_memory.get("customer_first_name") or "").strip()
        if cust_tag_base and call_memory.get("name_used_count", 0) >= 1:
            out = re.sub(
                rf"^\s*{re.escape(cust_tag_base)}\s*(?:గారు|జీ|ji)?[,!\s]+",
                "",
                out,
                flags=re.IGNORECASE,
            ).strip()
            if out and out[0].islower():
                out = out[0].upper() + out[1:]
        used_qs = list(call_memory.get("used_questions") or [])
        sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", out) if s.strip()]
        pres_norm = (preserve_suffix or "").strip()
        last_is_preserved = bool(pres_norm and sents and (pres_norm in sents[-1] or sents[-1] in pres_norm))
        if len(sents) >= 2 and sents[-1].endswith("?") and not last_is_preserved:
            q_key = _normalize_question_key(sents[-1])
            stop = {"sir", "madam", "అండి", "మీరు", "మీ", "లో", "కి", "do", "you", "your", "are"}
            q_words = set(q_key.split()) - stop
            is_dup_q = any(
                q_key == prev_k
                or (
                    len(q_words) >= 3
                    and len(q_words & (set(prev_k.split()) - stop))
                    >= max(3, int(len(q_words) * 0.7))
                )
                for prev_k in (_normalize_question_key(pq) for pq in used_qs)
            )
            if is_dup_q:
                sents = sents[:-1]
                out = " ".join(sents).strip()
    if preserve_suffix and preserve_suffix.strip() and preserve_suffix.strip() not in out:
        out = f"{out} {preserve_suffix.strip()}".strip() if out else preserve_suffix.strip()
    return out


def record_call_phrases(
    text: str,
    call_memory: Optional[Dict[str, Any]],
    *,
    used_part: Optional[str] = None,
) -> None:
    """Record opener reaction, question, and explain-mode section in call_memory and unified profile."""
    if not call_memory or not text:
        return
    used_rx = call_memory.setdefault("used_reactions", [])
    prof = call_memory.get("customer_profile")
    c_state = call_memory.get("call_state")
    phrases = prof.setdefault("phrases_used", []) if isinstance(prof, dict) else call_memory.setdefault("phrases_used", [])

    def _add_phrase(p: str) -> None:
        clean_p = p.strip()
        if clean_p and clean_p.lower() not in {x.lower() for x in phrases}:
            phrases.append(clean_p)
            if len(phrases) > 24:
                del phrases[:-24]
        if isinstance(c_state, dict):
            c_state["phrases_used"] = list(phrases)

    m_rx = _REACTION_EXTRACT_RE.match(text.strip())
    if m_rx:
        opener = re.sub(r"\b(?:sir|madam|అండి)\b", "", m_rx.group(1), flags=re.IGNORECASE).strip()
        if opener and opener.lower() not in {x.lower() for x in used_rx}:
            used_rx.append(opener)
            if len(used_rx) > 12:
                del used_rx[:-12]
        if opener:
            _add_phrase(opener)

    used_qs = call_memory.setdefault("used_questions", [])
    for sent in re.split(r"(?<=[.!?।])\s+", text.strip()):
        s = sent.strip()
        if s.endswith("?") and len(s.split()) >= 3:
            if s not in used_qs:
                used_qs.append(s)
                if len(used_qs) > 12:
                    del used_qs[:-12]
            _add_phrase(s)

    if used_part:
        covered = call_memory.setdefault("explain_parts_covered", [])
        if used_part not in covered:
            covered.append(used_part)
    if re.search(r"\b(?:orders?|deliver(?:y|ies)|రోజుకి\s+ఎన్ని|ఎన్ని\s+orders|ఎన్ని\s+deliveries)\b", text, flags=re.IGNORECASE) and "?" in text:
        asked_topics = call_memory.setdefault("asked_topics", [])
        if "volume" not in asked_topics:
            asked_topics.append("volume")
    cust_first = str(call_memory.get("customer_first_name") or "").strip()
    if cust_first and re.search(rf"\b{re.escape(cust_first)}\b", text, flags=re.IGNORECASE):
        call_memory["name_used_count"] = int(call_memory.get("name_used_count", 0)) + 1

_SENSITIVE_UNLISTED_METRICS = (
    "revenue",
    "turnover",
    "annual income",
    "profit",
    "loss",
    "ebitda",
    "valuation",
    "funding",
    "bank account",
    "tax id",
    "gstin",
    "ఆదాయం",
    "लाभ",
    "रेवेन्यू",
    "टर्नओवर",
)

_GENERAL_CONCEPT_CUES = (
    "in general",
    "generally",
    "general knowledge",
    "general concept",
    "compare",
    "compared to",
    "difference between",
    "versus",
    " vs ",
    "artificial intelligence",
    "machine learning",
    "generative ai",
    "retrieval-augmented generation",
    "retrieval augmented generation",
    "large language model",
    "what is ai",
    "about ai",
    "java",
    "python",
    "javascript",
    "polymorphism",
    "object oriented",
    "oop",
    "cloud computing",
    "కృత్రిమ మేధ",
    "కృత్రిమ మేధస్సు",
    "जावा",
    "आर्टिफिशियल इंटेलिजेंस",
    "एआई",
)

_FOLLOW_UP_CUES = (
    "tell me more",
    "more details",
    "more about",
    "elaborate",
    "explain further",
    "explain that",
    "what about that",
    "about that",
    "about it",
    "what else",
    "continue",
    "clarify",
    "దాని గురించి",
    "ఇంకా చెప్పండి",
    "మరింత",
    "उसके बारे में",
    "और बताइए",
    "विस्तार से",
)

_PRONOUN_RE = re.compile(r"\b(it|that|this|they|them|their|those|these|he|she|his|her)\b", re.IGNORECASE)
_PRIVATE_INFO_RE = re.compile(
    r"\b(my account|my order|my phone|my email|my details|customer record|previous summary|account balance)\b",
    re.IGNORECASE,
)
_GENERIC_DOC_TOKENS = {
    "pdf",
    "docx",
    "doc",
    "txt",
    "file",
    "document",
    "profile",
    "corporate",
    "company",
    "resume",
    "knowledge",
    "notes",
    "data",
    "info",
    "about",
}


_DOC_TERMS_CACHE: Dict[str, Tuple[float, Set[str]]] = {}
_DOC_TERMS_TTL_SECONDS = 120.0


def invalidate_doc_terms_cache() -> None:
    _DOC_TERMS_CACHE.clear()


def _collect_doc_terms(db: Session) -> Set[str]:
    """Collect meaningful non-generic terms from uploaded KnowledgeDocument names/titles with 30s cache."""
    try:
        bind_key = str(getattr(db.get_bind(), "url", "default"))
    except Exception:
        bind_key = "default"
    now = time.monotonic()
    cached = _DOC_TERMS_CACHE.get(bind_key)
    if cached is not None and (now - cached[0]) <= _DOC_TERMS_TTL_SECONDS:
        return set(cached[1])

    terms: Set[str] = set()
    try:
        rows = db.execute(
            select(KnowledgeDocument.name, KnowledgeDocument.document_title).limit(50)
        ).all()
        for name, title in rows:
            for raw in (name, title):
                if not raw:
                    continue
                stem = re.sub(r"\.[a-z0-9]{1,5}$", "", str(raw), flags=re.IGNORECASE)
                for tok in re.split(r"[^a-zA-Z0-9\u0900-\u097F\u0C00-\u0C7F]+", stem):
                    low = tok.strip().lower()
                    if len(low) >= 3 and low not in _GENERIC_DOC_TOKENS:
                        terms.add(low)
        _DOC_TERMS_CACHE[bind_key] = (now, set(terms))
    except Exception:
        pass
    return terms


def _is_company_query(text_lower: str, doc_terms: Set[str]) -> bool:
    if any(anchor in text_lower for anchor in _COMPANY_ANCHORS):
        return True
    if any(metric in text_lower for metric in _SENSITIVE_UNLISTED_METRICS) and (
        "company" in text_lower or "myshopzzy" in text_lower or "shopzzy" in text_lower or "your" in text_lower
    ):
        return True
    tokens = set(re.split(r"[^a-zA-Z0-9\u0900-\u097F\u0C00-\u0C7F]+", text_lower))
    return bool(tokens & doc_terms)


_KB_INQUIRY_CUE_RE = re.compile(
    r"(?:\?|\b(what|which|how|when|where|who|why|can you|can i|could|do you|does|is there|are there|"
    r"price|pricing|cost|how much|rupees|plan|plans|pro|advance|international|trial|free trial|commission|"
    r"gst|domain|pos|point of sale|shiprocket|shipmozo|shipping|delivery|tracking|guarantee|refund|migrate|migration|"
    r"feature|features|details|explain|tell me|describe|compare|difference|website url|contact|email|phone|"
    r"sku|moq|seo|category|categories|bulk|excel|abandoned|employee|staff|accounts|expense|coupon|theme|banner|add|upload)\b|"
    r"₹|ఉందా|ఎంత|ఏమిటి|ఏంటి|ఎలా|గురించి|చెప్పండి\?|వివరాలు\s*చెప్ప|ప్లాన్\s*చెప్ప|పనిచేస్తుంది|వస్తుంది|యాడ్|అవుతుంది|ఎందుకు|డెలివరీ|బిల్లింగ్|ఫీచర్స్|"
    r"क्या|कितने|बताइए|समझाइए|कैसे|कौन)",
    re.IGNORECASE,
)


def _format_voice_context_block(match: Dict[str, Any], *, explain_mode: bool = False) -> str:
    """Format KB_TOPIC + Spoken Summary, including full factual details in Explain Mode."""
    raw = (match.get("content") or "").strip()
    header = (
        f"[Source: {match['document_name']}"
        f"{' · p.' + str(match['page_number']) if match.get('page_number') else ''}"
        f" · Chunk #{m_idx}]"
        if (m_idx := match.get("chunk_index")) is not None
        else f"[Source: {match['document_name']}]"
    )
    max_detail_chars = 1200 if explain_mode else 360
    if not raw.startswith("KB_TOPIC:"):
        trimmed = raw[:max_detail_chars] + ("..." if len(raw) > max_detail_chars else "")
        return f"{header}\n{trimmed}"

    kept_lines: List[str] = []
    detail_chars = 0
    in_details = False
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("KB_TOPIC:", "Spoken Summary:")):
            kept_lines.append(s)
            continue
        if s.startswith(("Topic ID:", "Common Customer Questions:")):
            continue
        if s.startswith("Complete Reference Details:"):
            in_details = True
            kept_lines.append(s)
            continue
        if in_details or not kept_lines:
            if detail_chars + len(s) > max_detail_chars:
                rem = max(0, max_detail_chars - detail_chars)
                if rem > 40:
                    kept_lines.append(s[:rem].rstrip() + "...")
                break
            kept_lines.append(s)
            detail_chars += len(s)
    kept = _scrub_unconfirmed_claims("\n".join(kept_lines))
    return f"{header}\n{kept}" if kept else header


_DECLINE_PHRASES = (
    "not interested",
    "no thanks",
    "no thank you",
    "no need",
    "don't call",
    "do not call",
    "stop calling",
    "busy right now",
    "not looking for",
    "don't want a website",
    "do not want a website",
    "wrong number",
    "రాంగ్ నంబర్",
    "leave it",
    "వద్దు",
    "ఇంట్రెస్ట్ లేదు",
    "interest లేదు",
    "అవసరం లేదు",
    "కాల్ చేయకండి",
    "नहीं चाहिए",
    "दिलचस्पी नहीं",
    "इंतरेस्ट नहीं",
    "कॉल मत",
    "व्यस्त हूँ",
)

_ENQUIRY_NOT_REMEMBERED_RE = re.compile(
    r"(?:గుర్తు\s*లేదు|గుర్తుకు\s*రావడం\s*లేదు|మర్చిపోయా|నేను\s*చేయలేదు|"
    r"\b(?:don'?t|do\s+not|didn'?t|did\s+not|cannot|can'?t)\s+remember\b|"
    r"\b(?:didn'?t|did\s+not)\s+(?:enquire|fill|apply|submit)\b|"
    r"याद\s*नहीं|मैंने\s*नहीं\s*किया)",
    re.IGNORECASE,
)

_BUSY_LATER_PHRASES = (
    "busy గా ఉన్నాను",
    "busy ga unnanu",
    "కొంచెం busy",
    "ఇప్పుడు busy",
    "tarvata call",
    "later",
    "free ga unnappudu",
    "time లేదు",
)

_AI_IDENTITY_PHRASES = (
    "robot",
    "రోబోట్",
    "real person",
    "are you ai",
    "you ai",
    "ai ఆ",
    "మీరు ai",
    "మీరు bot",
    "human ఆ",
    "నిజమైన మనిషా",
)

_WHO_IS_CALLING_PHRASES = (
    "ఎవరు",
    "ఎక్కడ నుంచి",
    "evaru",
    "ekkada nunchi",
    "who is this",
    "who is calling",
    "calling from where",
)

_OBJECTION_EXCEPTION_CUES = (
    "commission",
    "guarantee",
    "coding",
    "technical",
    "how much",
    "price",
    "plan",
    "instagram చాలు",
    "ఆలోచించి",
)


def classify_conversation_intent(
    query: str,
    history: Optional[List[Dict[str, str]]] = None,
    *,
    doc_terms: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Classify turn intent for hybrid RAG + general knowledge + escalation routing."""
    clean = (query or "").strip()
    lower = clean.lower()
    stripped = re.sub(r"[?.!,।]+$", "", lower).strip()
    docs = doc_terms or set()
    hist = history or []
    word_count = len(stripped.split())

    # 0. Enquiry not remembered -> stage machine handles politely without treating as decline
    if _ENQUIRY_NOT_REMEMBERED_RE.search(clean) and not any(d in lower for d in ("wrong number", "రాంగ్ నంబర్", "not interested", "ఇంట్రెస్ట్ లేదు", "వద్దు")):
        return {
            "route": "discovery_reply",
            "use_rag": False,
            "use_general_knowledge": False,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 0a. Polite decline / wrong number / stop calling respect check
    if (
        "?" not in clean
        and (
            any(phrase in lower for phrase in _DECLINE_PHRASES)
            or stripped in {"not now", "not right now"}
        )
        and not any(exc in lower for exc in _OBJECTION_EXCEPTION_CUES)
    ):
        return {
            "route": "polite_decline",
            "use_rag": False,
            "use_general_knowledge": True,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 0b. Busy caller wanting a later callback -> ask free time politely without pitching
    if (
        "?" not in clean
        and any(phrase in lower for phrase in _BUSY_LATER_PHRASES)
        and not any(phrase in lower for phrase in _DECLINE_PHRASES)
    ):
        return {
            "route": "polite_busy",
            "use_rag": False,
            "use_general_knowledge": False,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 0c. Caller asks "Are you a robot / real person?" -> honest AI disclosure + offer human callback
    if any(phrase in lower for phrase in _AI_IDENTITY_PHRASES):
        return {
            "route": "ai_identity",
            "use_rag": False,
            "use_general_knowledge": False,
            "escalation_requested": True,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 0d. Caller asks "ఎవరు? / ఎక్కడ నుంచి?" at opening
    if word_count <= 5 and any(phrase in lower for phrase in _WHO_IS_CALLING_PHRASES):
        return {
            "route": "discovery_reply",
            "use_rag": False,
            "use_general_knowledge": False,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 0e. Short opening confirmation during small-step greeting -> follow Step B / Step C flow
    if len(hist) <= 4 and _OPENING_CONFIRM_RE.match(clean):
        return {
            "route": "discovery_reply",
            "use_rag": False,
            "use_general_knowledge": False,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 1. Human escalation / demo / callback check first (keep RAG enabled if they also asked a MyShopzzy fact question)
    if any(phrase in lower for phrase in _HUMAN_TRANSFER_PHRASES):
        needs_fact_lookup = _is_company_query(lower, docs)
        return {
            "route": "human_transfer",
            "use_rag": needs_fact_lookup,
            "use_general_knowledge": False,
            "escalation_requested": True,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 2. Pure greeting / pleasantry check (keep greeting short unless followed by real question)
    if stripped in _GREETING_EXACT or (
        word_count <= 5
        and any(stripped.startswith(p) for p in _GREETING_PREFIXES)
        and not _is_company_query(lower, docs)
    ):
        return {
            "route": "greeting",
            "use_rag": False,
            "use_general_knowledge": True,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    has_company = _is_company_query(lower, docs)
    has_general = any(cue in lower for cue in _GENERAL_CONCEPT_CUES)

    # 3. Conversational follow-up inheritance from prior user turns
    is_follow_up = bool(hist) and (
        any(cue in lower for cue in _FOLLOW_UP_CUES)
        or (word_count <= 7 and bool(_PRONOUN_RE.search(lower)) and not has_company and not has_general)
    )
    if is_follow_up and not has_company:
        prev_user_msgs = [
            (m.get("content") or "").strip()
            for m in reversed(hist)
            if m.get("role") == "customer" and (m.get("content") or "").strip()
        ]
        if prev_user_msgs:
            prev_text = prev_user_msgs[0]
            prev_lower = prev_text.lower()
            prev_was_company = _is_company_query(prev_lower, docs)
            if prev_was_company:
                return {
                    "route": "follow_up_company",
                    "use_rag": True,
                    "use_general_knowledge": any(cue in prev_lower for cue in _GENERAL_CONCEPT_CUES),
                    "escalation_requested": False,
                    "is_follow_up": True,
                    "search_query": _expand_voice_search_query(f"{prev_text} {clean}"),
                }
            return {
                "route": "follow_up_general",
                "use_rag": False,
                "use_general_knowledge": True,
                "escalation_requested": False,
                "is_follow_up": True,
                "search_query": clean,
            }

    # 4. Mixed MyShopzzy + general knowledge query
    if has_company and has_general:
        return {
            "route": "mixed",
            "use_rag": True,
            "use_general_knowledge": True,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": _expand_voice_search_query(clean),
        }

    # 5. Discovery statement without a product/pricing/feature question -> skip RAG latency cleanly (0ms)
    if (
        has_company
        and not has_general
        and not _KB_INQUIRY_CUE_RE.search(clean)
        and not any(m in lower for m in _SENSITIVE_UNLISTED_METRICS)
        and (
            _DISCOVERY_BUSINESS_RE.search(clean)
            or _DISCOVERY_CHANNELS_RE.search(clean)
            or _DISCOVERY_WEBSITE_YES_RE.search(clean)
            or _DISCOVERY_WEBSITE_NO_RE.search(clean)
            or _DISCOVERY_PLATFORM_RE.search(clean)
        )
    ):
        return {
            "route": "discovery_reply",
            "use_rag": False,
            "use_general_knowledge": False,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 6. MyShopzzy / Knowledge-base specific query
    if has_company:
        return {
            "route": "company_specific",
            "use_rag": True,
            "use_general_knowledge": False,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": _expand_voice_search_query(clean),
        }

    # 6. Ambiguous ultra-short utterance without prior context
    if word_count <= 2 and stripped in {"help", "details", "info", "information", "explain", "support"} and not hist:
        return {
            "route": "clarification",
            "use_rag": False,
            "use_general_knowledge": True,
            "escalation_requested": False,
            "is_follow_up": False,
            "search_query": clean,
        }

    # 7. Default for unrelated queries -> general knowledge response via Gemini
    return {
        "route": "general_knowledge",
        "use_rag": False,
        "use_general_knowledge": True,
        "escalation_requested": False,
        "is_follow_up": False,
        "search_query": clean,
    }


_DISCOVERY_BUSINESS_RE = re.compile(
    r"(?:\b(clothing|clothes|fashion|saree|sarees|kurti|apparel|garment|garments|textile|textiles|"
    r"jewell?ery|footwear|shoe|cosmetic|cosmetics|beauty|"
    r"vegetable|vegetables|fruit|fruits|dairy|milk|grocery|groceries|kirana|electronic|electronics|"
    r"furniture|decor|gift|bakery|cake|food|pickle|spice|mobile|mobiles|sweet|sweets|"
    r"wholesale|manufactur\w*|handcraft|boutique|pharmacy|medical|pet|stationery|book|toy|"
    r"dukaan|dukan|business|shop|store|brand)\b|కూరగాయలు|వెజిటబుల్|బట్టలు|కిరాణా|బిజినెస్|వ్యాపారం|దుకాణం|షాపు|बिज़नेस|व्यापार|दुकान|कपड़े|कॉस्मेटिक्स|ज्वेलरी|सब्जी)",
    re.IGNORECASE,
)
_DISCOVERY_WEBSITE_YES_RE = re.compile(
    r"(?:\b(existing website|already have (?:a )?(?:web)?site|have (?:a |our )?(?:web)?site|"
    r"my (?:web)?site|website undi|site undi|website hai|site hai|yes website|"
    r"shopify|woocommerce|wordpress|wix|magento|opencart|dukaan|bikayi)\b|(?:website|వెబ్‌?సైట్)\s*ఉంది|\bఉంది\b|वेबसाइट है)",
    re.IGNORECASE,
)
_DISCOVERY_WEBSITE_NO_RE = re.compile(
    r"(?:\b(no website|don'?t have (?:a |any )?(?:web)?site|do not have (?:a |any )?(?:web)?site|"
    r"haven'?t built|without (?:a )?(?:web)?site|no site yet|not yet|"
    r"website ledh?u|site ledh?u|website nahi(?: hai)?|site nahi(?: hai)?)\b|(?:website|వెబ్‌?సైట్)\s*లేదు|ఇంకా\s*లేదు|\bలేదు\b|वेबसाइट नहीं)",
    re.IGNORECASE,
)
_DISCOVERY_PLATFORM_RE = re.compile(
    r"\b(shopify|woocommerce|wordpress|wix|magento|opencart|dukaan|bikayi|godaddy|squarespace|custom(?: built| code| website)?|php|react|html)\b",
    re.IGNORECASE,
)
_DISCOVERY_CHANNELS_RE = re.compile(
    r"(?:\b(instagram|insta|whatsapp|facebook|social media|offline|physical shop|physical store|"
    r"retail shop|walk-?in|counter|online|amazon|flipkart|meesho|selling through|both online and offline)\b|"
    r"ఇన్‌?స్టా|వాట్సాప్|ఆన్‌లైన్|ఆఫ్‌లైన్|इंस्टाग्राम|व्हाट्सएप|व्हाट्सऐप|ऑनलाइन|ऑफलाइन)",
    re.IGNORECASE,
)
_DISCOVERY_CHALLENGES_RE = re.compile(
    r"(?:\b(challenge|problem|issue|difficult\w*|struggl\w*|manual\w*|time[- ]?consuming|"
    r"manage orders|order management|billing|pos|point of sale|inventory|stock|shipping|"
    r"delivery|abandoned|track\w*|bulk upload|excel|staff|employee|account\w*|expense|"
    r"international|multi[- ]?currency|usd|grow\w*|scal\w*|messy|sync\w*|dm orders|shiprocket|shipmozo)\b|"
    r"డెలివరీ|ఆర్డర్|సమస్య|कठिनाई|दिक्कत|परेशानी|ऑर्डर)",
    re.IGNORECASE,
)


_OPENING_CONFIRM_RE = re.compile(
    r"^\s*(?:ఆ\s+|యా\s+)?(?:yes|yeah|yep|speaking|this is|tell me|go ahead|sure|ok|okay|fine|"
    r"అవును|అవునండి|హా|హలో|చెప్పండి|మాట్లాడండి|హా చెప్పండి|haan|ji|hanji|boliye|bataiye)"
    r"(?:[\s.,!?।]+(?:చెప్పండి|మాట్లాడండి|tell me|go ahead|speaking|నేను|sir))?[\s.,!?।]*$",
    re.IGNORECASE,
)

_SHORT_ACK_ONLY_RE = re.compile(
    r"^\s*(?:haa+|ha+|yes+|yeah+|yep|ok(?:ay)?|sure|fine|right|hmm+|hm+|ji|haan+ji?|haan+|"
    r"హా+|ఆ+|అవును|అవునండి|సరే|చెప్పండి|హలో|హమ్+|ఓకే|మాట్లాడండి)"
    r"(?:[\s.,!?।]+(?:సరే|చెప్పండి|ok(?:ay)?|sir|madam|హా|అవును|tell me))?[\s.,!?।]*$",
    re.IGNORECASE,
)


def _match_cached_voice_faq(
    *,
    query: str,
    language: str,
    honorific: str,
    kb_ready: bool,
    profile: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Return instant KB-grounded <=20-word answer for repeated common pricing/feature questions."""
    if not kb_ready or not query:
        return None
    clean = re.sub(r"\s+", " ", query.strip())
    words = clean.split()
    if len(words) > 12:
        return None
    low = clean.lower()
    if any(bad in low for bad in ("too high", "expensive", "discount", "guarantee", "custom", "refund", "commission", "ఎక్కువ", "మెహంగా")):
        return None

    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    en_hon_comma = f" {hon}," if hon in {"sir", "madam"} else ","
    en_q_hon = f", {hon}" if hon in {"sir", "madam"} else ""
    hi_hon = hon if hon in {"sir", "madam"} else "जी"

    asks_price = any(k in low for k in ("price", "pricing", "plan", "cost", "charges", "rate", "fee", "ఎంత", "రేటు", "ధర", "कितना", "प्राइस", "प्लान"))
    asks_features = any(k in low for k in ("features", "what do you offer", "what does myshopzzy", "benefits", "ఏమేం", "ఫీచర్స్", "क्या मिलेगा", "फीचर्स"))

    has_pro = "pro" in low
    has_adv = "advance" in low
    has_intl = any(k in low for k in ("international", "usd", "multi-currency", "abroad", "overseas"))

    if any(k in low for k in ("price", "pricing", "cost", "charges", "rate", "fee", "ఎంత", "రేటు", "ధర", "कितना", "प्राइस")) or asks_features:
        if (has_pro and has_adv) or (
            any(k in low for k in ("which features", "what features", "ఏ features", "features ఉంటాయి", "తేడా", "difference"))
            and (has_pro or has_adv or "plan" in low)
        ):
            if language == "English":
                return f"Features vary a little depending on the plan{en_q_hon}, so I will show you the exact right fit for your business in the demo."
            if language == "Hindi":
                return f"Plan के हिसाब से features थोड़े बदलते हैं {hi_hon}, demo में आपके business के लिए सही plan दिखा दूँगा।"
            return f"Plan బట్టి features కొంచెం మారుతాయి {hon}, demo లో మీ business కి ఏ plan సరిపోతుందో exact గా చూపిస్తా."

    if asks_features and not asks_price:
        return _build_tailored_features_reply(profile, language=language, honorific=hon)

    if asks_price:
        if (has_pro or (not has_adv and not has_intl and not any(k in low for k in ("plans", "packages", "all", "list")))) and not has_adv and not has_intl:
            if language == "English":
                return "Pro plan is one thousand nine hundred ninety-nine rupees a year, sir, which works out to just about one sixty-seven rupees a month."
            if language == "Hindi":
                return f"Pro plan साल का one thousand nine hundred ninety-nine rupees है {hi_hon}, यानी महीने का लगभग one sixty-seven rupees मात्र।"
            return f"Pro plan సంవత్సరానికి one thousand nine hundred ninety-nine rupees {hon}, అంటే నెలకి దాదాపు one sixty-seven rupees మాత్రమే."
        if has_adv and not has_pro and not has_intl:
            if language == "English":
                return f"Advance plan is two thousand nine hundred ninety-nine rupees a year{en_q_hon}."
            if language == "Hindi":
                return f"Advance plan साल का two thousand nine hundred ninety-nine rupees है {hi_hon}।"
            return f"Advance plan సంవత్సరానికి two thousand nine hundred ninety-nine rupees {hon}."
        if has_intl and not has_pro and not has_adv:
            if language == "English":
                return f"International plan is nine thousand five hundred ninety-nine rupees a year for multi-currency selling{en_q_hon}."
            if language == "Hindi":
                return f"International plan साल का nine thousand five hundred ninety-nine rupees है, multi-currency के लिए।"
            return f"International plan సంవత్సరానికి nine thousand five hundred ninety-nine rupees {hon}, multi-currency selling కి వస్తుంది."
        if any(k in low for k in ("plans", "pricing", "packages", "all", "list", "plan ఎంత", "plans ఏంటి")):
            if language == "English":
                return f"Annual plans are Pro one thousand nine hundred ninety-nine rupees, Advance two thousand nine hundred ninety-nine rupees, and International nine thousand five hundred ninety-nine rupees{en_q_hon}."
            if language == "Hindi":
                return f"Plans साल के Pro one thousand nine hundred ninety-nine, Advance two thousand nine hundred ninety-nine और International nine thousand five hundred ninety-nine rupees हैं {hi_hon}।"
            return f"Pro సంవత్సరానికి one thousand nine hundred ninety-nine rupees, Advance two thousand nine hundred ninety-nine, International nine thousand five hundred ninety-nine rupees {hon}."
    return None


def _build_tailored_features_reply(
    profile: Optional[Dict[str, Any]],
    *,
    language: str,
    honorific: str,
) -> str:
    """Build concrete 2-3 sentence feature answer tailored to customer's business without jargon or digits."""
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    en_tail = f" {hon}" if hon in {"sir", "madam"} else ""
    prof = profile or {}
    biz = str(prof.get("business_type") or "").lower()
    channels = [str(c).lower() for c in (prof.get("sales_channels") or [])]
    has_shop = bool(prof.get("has_physical_shop") or prof.get("needs_pos") or "shop" in channels)

    if language == "English":
        if "jewel" in biz:
            s1 = f"For your jewellery store{en_tail}, you can add up to ten photos plus product videos organized neatly by categories like rings, chains, and earrings."
        elif any(k in biz for k in ("veg", "fruit", "grocery", "kirana")):
            s1 = f"For vegetables and grocery{en_tail}, you get weight variants like five hundred grams and one kg with separate prices and stock, plus all daily orders in one dashboard."
        elif any(k in biz for k in ("cloth", "saree", "apparel", "footwear")):
            s1 = f"For clothing and footwear{en_tail}, you get size variants with their own stock, categories, and offer coupons."
        else:
            s1 = f"With MyShopzzy{en_tail}, customers browse your branded website and place direct orders into one dashboard instead of messy chats."
        parts = [s1]
        if has_shop:
            parts.append("If you have a shop, POS billing handles cash, card, UPI, and GST bills synced with online orders.")
        elif "instagram" in channels or "whatsapp" in channels:
            parts.append("You also see abandoned-cart details for easy follow-up and Shiprocket delivery tracking.")
        else:
            parts.append("You get Shiprocket and Shipmozo delivery tracking, bulk Excel upload, and coupons.")
        return " ".join(parts[:3])

    if language == "Hindi":
        if "jewel" in biz:
            return f"Jewellery के लिए हर product में ten photos और videos, categories और branded website मिलती है {hi_hon}। Delivery tracking और direct online orders एक dashboard में रहते हैं।"
        return f"MyShopzzy में weight या size variants, direct order dashboard, और Shiprocket delivery tracking मिलता है {hi_hon}। Shop होने पर POS billing से cash, card, UPI और GST बिल भी जुड़ जाते हैं।"

    # Telugu / Tenglish (default)
    if "jewel" in biz:
        s1 = f"మీ jewellery store కోసం ఒక్కో product కి ten photos ఇంకా product videos పెట్టుకోవచ్చు {hon}."
        s2 = "Rings, chains, earrings లాంటి categories తో branded website వస్తుంది, customers లో trust పెరుగుతుంది."
    elif any(k in biz for k in ("veg", "fruit", "grocery", "kirana")):
        s1 = f"మీ vegetables business కోసం five hundred grams, one kg లాంటి weight variants, వాటికి separate price ఇంకా stock పెట్టుకోవచ్చు {hon}."
        s2 = "రోజూ వచ్చే orders అన్నీ WhatsApp లో వెతకకుండా ఒకే dashboard లో కనిపిస్తాయి, Shiprocket ద్వారా delivery కూడా ఉంటుంది."
    elif any(k in biz for k in ("cloth", "saree", "apparel", "footwear")):
        s1 = f"మీ clothing business కోసం S, M, L, XL size variants, categories ఇంకా offer coupons పెట్టుకోవచ్చు {hon}."
        s2 = "Customers direct గా website లో order చేస్తారు, delivery tracking కూడా సులభంగా ఉంటుంది."
    else:
        s1 = f"మీ website లో customers direct గా products చూసి order, payment చేయొచ్చు {hon}, అన్ని orders ఒకే dashboard లో వస్తాయి."
        s2 = "Delivery కోసం Shiprocket, Shipmozo tracking ఇంకా coupons లాంటి tools అన్నీ ఉంటాయి."

    parts = [s1, s2]
    if has_shop:
        parts.append("Shop ఉంటే POS billing లో GST bill, cash, card, UPI అన్నీ ఇదే dashboard లో manage అవుతాయి.")
    elif any(c in channels for c in ("instagram", "whatsapp")) and "jewel" not in biz:
        parts.append("ఎవరైనా order మధ్యలో ఆపేస్తే abandoned-cart details కూడా కనిపిస్తాయి, follow-up easy అవుతుంది.")
    return " ".join(parts[:3])


def _match_section4_rule_reply(
    query: str,
    *,
    profile: Optional[Dict[str, Any]],
    language: str,
    honorific: str,
) -> Optional[Tuple[str, str]]:
    """Return exact Section 4 reply tuple (stage_label, reply) for objections, AI disclosure, or Pro-plan-diff queries."""
    clean = (query or "").strip()
    low = clean.lower()
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    en_tail = f", {hon}" if hon in {"sir", "madam"} else ""

    if any(p in low for p in _AI_IDENTITY_PHRASES):
        if language == "English":
            return ("AI_IDENTITY_DISCLOSURE", f"I am MyShopzzy's AI assistant{en_tail}. If you'd like, I can arrange a call with someone from our team.")
        if language == "Hindi":
            return ("AI_IDENTITY_DISCLOSURE", f"मैं MyShopzzy का AI assistant हूँ {hi_hon}। चाहें तो हमारी team से किसी के साथ call arrange कर दूँगा।")
        return ("AI_IDENTITY_DISCLOSURE", f"నేను MyShopzzy AI assistant ని {hon}. కావాలంటే మా team నుంచి ఒకరితో call arrange చేస్తా.")

    if ("pro" in low or "advance" in low) and any(
        k in low for k in ("which features", "what features", "ఏ features", "features ఉంటాయి", "తేడా", "difference", "in the pro", "pro లో")
    ):
        if language == "English":
            return ("PLAN_FEATURES_UNSPECIFIED", f"Features vary slightly by plan{en_tail}. During the demo, I will show you the exact right plan for your business.")
        if language == "Hindi":
            return ("PLAN_FEATURES_UNSPECIFIED", f"Plan के हिसाब से features थोड़े बदलते हैं {hi_hon}। Demo में आपके business के लिए सही plan दिखा दूँगा।")
        return ("PLAN_FEATURES_UNSPECIFIED", f"Plan బట్టి features కొంచెం మారుతాయి {hon}, demo లో మీ business కి ఏ plan సరిపోతుందో exact గా చూపిస్తా.")

    if any(k in low for k in ("price ఎక్కువ", "costly", "expensive", "రేటు ఎక్కువ", "too high", "too expensive", "మరీ ఎక్కువ")):
        if language == "English":
            return ("OBJECTION_PRICE", f"I understand{en_tail}. Pro works out to less than six rupees a day. Have a look at the demo once and decide.")
        if language == "Hindi":
            return ("OBJECTION_PRICE", f"समझ सकता हूँ {hi_hon}। Pro दिन के छह रुपये से भी कम पड़ता है। एक बार demo देखकर decide कीजिए।")
        return ("OBJECTION_PRICE", f"అర్థమైంది {hon}. Pro అయితే రోజుకి ఆరు rupees కంటే తక్కువే. ఒకసారి demo చూసి decide చేయండి.")

    if ("instagram" in low or "whatsapp" in low) and any(k in low for k in ("చాలు", "enough", "కాదు", "అవసరం లేదు", "sufficient")):
        if language == "English":
            return ("OBJECTION_INSTAGRAM", f"Keep using Instagram{en_tail}. With a website, customers order and pay directly, saving your time on DMs.")
        if language == "Hindi":
            return ("OBJECTION_INSTAGRAM", f"Instagram ज़रूर जारी रखिए {hi_hon}। Website होने से customers सीधे order और payment करते हैं, DMs में समय बचता है।")
        return ("OBJECTION_INSTAGRAM", f"Instagram continue చేయండి {hon}. Website ఉంటే customers direct గా order, payment చేస్తారు, మీకు DMs లో time save అవుతుంది.")

    if any(k in low for k in ("ఆలోచించి చెప్తా", "think about it", "తర్వాత చెప్తా", "सोचकर")):
        if language == "English":
            return ("OBJECTION_THINK", f"Sure{en_tail}. Seeing the demo makes it easy to decide, it only takes ten minutes.")
        if language == "Hindi":
            return ("OBJECTION_THINK", f"बिल्कुल {hi_hon}। Demo देखने से decide करना आसान हो जाता है, बस दस मिनट लगेंगे।")
        return ("OBJECTION_THINK", f"తప్పకుండా {hon}. Demo చూస్తే decide చేయడం easy అవుతుంది, ఒక పది నిమిషాలే.")

    if any(k in low for k in ("sales guarantee", "guarantee ఉందా", "గ్యారెంటీ", "sales వస్తాయా")):
        if language == "English":
            return ("OBJECTION_GUARANTEE", f"We cannot give a sales guarantee{en_tail}, as that depends on products and marketing. However, you get all tools needed for online selling.")
        if language == "Hindi":
            return ("OBJECTION_GUARANTEE", f"Sales की guarantee नहीं दे सकते {hi_hon}, वह products और marketing पर निर्भर करता है। पर online selling के सारे tools मिलेंगे।")
        return ("OBJECTION_GUARANTEE", f"Sales guarantee ఇవ్వలేం {hon}, అది products, marketing బట్టి ఉంటుంది. కానీ online selling కి కావాల్సిన tools అన్నీ ఉంటాయి.")

    if any(k in low for k in ("no commission", "zero commission", "commission", "కమీషన్")) and any(
        k in low for k in ("ఉంటుందా", "ఎంత", "percentage", "charges", "extra")
    ):
        claims = load_sales_claims()
        if not bool((claims.get("no_commission") or {}).get("confirmed", False)):
            if bool((claims.get("gateway_note") or {}).get("confirmed", True)):
                if language == "English":
                    return ("UNKNOWN_COMMISSION_SAFE", f"Payment gateway charges depend on the gateway, and our team will share exact commission details{en_tail}.")
                return ("UNKNOWN_COMMISSION_SAFE", f"ఆ విషయం నేను guess చేసి చెప్పను {hon}. Payment gateway charges మాత్రం gateway బట్టి ఉండొచ్చు, మా team exact గా చెప్తారు.")
        elif bool((claims.get("gateway_note") or {}).get("confirmed", True)):
            return (
                "CONFIRMED_NO_COMMISSION",
                f"{claims['no_commission']['text']}. {claims['gateway_note']['text']}",
            )
    return None


def _analyze_sales_discovery_state(
    history: List[Dict[str, str]],
    query: str,
    *,
    customer_name: Optional[str] = None,
    customer: Optional[Any] = None,
    customer_gender: Optional[str] = None,
    honorific_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Infer caller opening step, discovery state, honorific, platform info, objections, and recent reactions."""
    customer_texts: List[str] = []
    assistant_texts: List[str] = []
    for msg in history or []:
        role = str(msg.get("role", "")).lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role in {"user", "customer"}:
            customer_texts.append(content)
        elif role in {"assistant", "ai", "model"}:
            assistant_texts.append(content)
    clean_query = (query or "").strip()
    customer_texts.append(clean_query)
    combined = " ".join(t for t in customer_texts if t)
    ai_combined = " ".join(assistant_texts).lower()

    hon = resolve_customer_honorific(
        customer=customer,
        customer_name=customer_name,
        customer_gender=customer_gender,
        honorific_override=honorific_override,
        history=history,
        query=clean_query,
    )

    last_ai = assistant_texts[-1].lower() if assistant_texts else ""
    recent_reactions: List[str] = []
    for rx in ("అవునా!", "ఓకే", "హా, అర్థమైంది", "చాలా బాగుంది", "సరే సరే", "oh nice", "super"):
        if rx.lower() in last_ai:
            recent_reactions.append(rx)

    has_opening_sent = any(
        k in ai_combined
        for k in (
            "గారా?",
            "గారేనా",
            "details ఇచ్చారు కదా",
            "online store details గురించి call చేశా",
            "calling about your online store",
            "call చేశా",
            "tarun మాట్లాడుతున్నా",
            "speaking with",
            "calling regarding that",
            "इसलिए call किया",
            "మాట్లాడొచ్చా",
        )
    )
    asked_two_minutes = any(
        k in ai_combined
        for k in ("two minutes", "2 minutes", "రెండు నిమిషాలు", "दो मिनट", "help చేస్తాం", "start their own online store")
    )
    asked_business = any(k in ai_combined for k in ("ఏ business", "ఏ products", "what business", "type of business", "what do you sell"))
    prev_customer_count = len(customer_texts) - 1
    is_who_query = len(clean_query.split()) <= 5 and any(p in clean_query.lower() for p in _WHO_IS_CALLING_PHRASES)
    is_short_confirm = bool(_OPENING_CONFIRM_RE.match(clean_query))
    is_short_ack = bool(
        _SHORT_ACK_ONLY_RE.match(clean_query)
        and len(clean_query.split()) <= 3
        and "?" not in clean_query
    )
    is_first_opening_ack = (
        has_opening_sent
        and not asked_two_minutes
        and prev_customer_count == 0
        and not is_who_query
        and "?" not in clean_query
        and len(clean_query.split()) <= 10
        and not _DISCOVERY_BUSINESS_RE.search(clean_query)
        and not any(
            kw in clean_query.lower()
            for kw in ("price", "plan", "cost", "busy", "wrong", "interest", "robot", "ఎంత", "कितना", "వద్దు", "బిజీ", "నहीं")
        )
    )
    en_hon_tail = f" {hon}" if hon in {"sir", "madam"} else ""

    opening_step_hint = ""
    if is_who_query:
        opening_step_hint = (
            "Caller asked who is calling. Answer in one short sentence matching their language: "
            f"'MyShopzzy నుంచి Tarun మాట్లాడుతున్నా {hon}. మీరు website లో online store గురించి details ఇచ్చారు కదా, ఒక two minutes మాట్లాడొచ్చా {hon}?' "
            f"(or in English: 'This is Tarun from MyShopzzy{',' + en_hon_tail if en_hon_tail else ''}. You shared details on our website—can we talk for two minutes{en_hon_tail}?')"
        )
    elif is_first_opening_ack or (has_opening_sent and not asked_two_minutes and prev_customer_count == 0 and is_short_confirm):
        opening_step_hint = (
            f"CALL FLOW STEP B (MANDATORY OVERRIDE): Customer replied to the opening. Say ONLY this exact short question and STOP—do NOT ask about their business or pitch yet: "
            f"'ఒక two minutes మాట్లాడొచ్చా {hon}?' "
            f"(Or in English if caller spoke English: 'Can we talk for two minutes{',' + en_hon_tail if en_hon_tail else ''}?')"
        )
    elif asked_two_minutes and not asked_business and prev_customer_count <= 2 and is_short_confirm:
        opening_step_hint = (
            "CALL FLOW STEP C: Customer agreed to two minutes. Ask straight away about their business with NO pitch yet: "
            f"'Super {hon}! మీరు ఏ business చేస్తున్నారు?' (or Indian English equivalent)."
        )

    has_website_yes = bool(_DISCOVERY_WEBSITE_YES_RE.search(combined))
    has_website_no = bool(_DISCOVERY_WEBSITE_NO_RE.search(combined))
    platform_known = bool(_DISCOVERY_PLATFORM_RE.search(combined))
    website_status_known = has_website_yes or has_website_no

    known = {
        "business_type": bool(_DISCOVERY_BUSINESS_RE.search(combined)),
        "selling_channels": bool(_DISCOVERY_CHANNELS_RE.search(combined)),
        "existing_website": website_status_known and (has_website_no or platform_known),
        "website_platform": platform_known or has_website_no,
        "challenges": bool(_DISCOVERY_CHALLENGES_RE.search(combined)),
    }

    asked_previously = {
        "business_type": any(k in ai_combined for k in ("what business", "type of business", "kind of business", "what do you sell", "ఏ బిజినెస్", "किस तरह का बिज़नेस")),
        "selling_channels": any(k in ai_combined for k in ("selling online", "instagram", "physical shop", "channels", "currently selling")),
        "existing_website": any(k in ai_combined for k in ("already have a website", "have a website", "which platform")),
        "challenges": any(k in ai_combined for k in ("challenge", "problem", "difficult", "bottleneck", "struggle")),
    }

    missing_labels: List[str] = []
    if not known["business_type"]:
        missing_labels.append("their business type or products")
    if not known["selling_channels"]:
        missing_labels.append("where they currently sell (physical shop, Instagram, WhatsApp, or online)")
    if not website_status_known:
        missing_labels.append("whether they already have a website, and which platform if they do")
    elif has_website_yes and not platform_known:
        missing_labels.append("which website platform they currently use")
    if not known["challenges"]:
        missing_labels.append("what main problem or bottleneck they want to solve")

    known_summary: List[str] = []
    if known["business_type"]:
        known_summary.append("business type shared")
    if known["selling_channels"]:
        known_summary.append("selling channels shared")
    if has_website_yes:
        known_summary.append("has existing website" + (" (platform named)" if platform_known else " (platform not yet named)"))
    elif has_website_no:
        known_summary.append("no existing website yet")
    if known["challenges"]:
        known_summary.append("challenges/needs shared")

    lower = combined.lower()
    if any(k in lower for k in ("international", "usd", "dollar", "multi-currency", "abroad", "export", "overseas")):
        plan_hint = "International Plan (₹9,599/year) for INR + USD multi-currency overseas selling"
    elif any(k in lower for k in ("grow", "scale", "expand", "advanced", "pos", "both online and offline", "staff", "employee")):
        plan_hint = "Pro (₹1,999/year) to start or Advance (₹2,999/year) for scaling—confirm exact Pro vs Advance diff via team if asked"
    else:
        plan_hint = "Pro Plan (₹1,999/year, ~₹167/month) for launching smoothly online"

    clean_cust = _extract_clean_customer_name(customer_name)
    return {
        "known": known,
        "known_summary": known_summary,
        "asked_previously": asked_previously,
        "missing_labels": missing_labels,
        "plan_hint": plan_hint,
        "discovery_complete": len(missing_labels) <= 1,
        "opening_step_hint": opening_step_hint,
        "recent_reactions": recent_reactions,
        "customer_name": clean_cust,
        "honorific": hon,
        "is_short_ack": is_short_ack,
    }


def _sanitize_voice_text_rules(text: str, *, honorific: str = "sir", language: Optional[str] = None) -> str:
    """Enforce claims guard, zero digits/₹, banned phrase removal, brand/Telugu hygiene, and single honorific per sentence."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    from app.services.sarvam_tts_service import prepare_for_speech

    clean = _scrub_unconfirmed_claims(clean)
    clean = prepare_for_speech(clean, language=language or "Telugu", for_tts=False, convert_all_digits=True)
    clean = re.sub(r"నమస్కారం\s+అండి[!,.\s]*", f"Hello {hon}, ", clean)
    clean = re.sub(r"\b(?:web(?:site)?\s+visitor|web\s+voice\s+visitor)\b", "customer", clean, flags=re.IGNORECASE)
    # Strip stray unrelated scripts (e.g., Bengali/Tamil/etc.) while keeping ASCII, Telugu, Devanagari
    if language == "Telugu":
        clean = re.sub(r"[\u0900-\u0BFF\u0C80-\u1FFF\u3000-\u9FFF]+", " ", clean)
    else:
        clean = re.sub(r"[\u0980-\u0BFF\u0C80-\u1FFF\u3000-\u9FFF]+", " ", clean)
    clean = re.sub(r"([a-zA-Z\u0C00-\u0C7F\u0900-\u097F]{2,}[.!?।])([\u0C00-\u0C7F\u0900-\u097FA-Z])", r"\1 \2", clean)
    clean = re.sub(r"([A-Za-z]{2,})([\u0C00-\u0C7F])", r"\1 \2", clean)
    clean = re.sub(r"([\u0C00-\u0C7F])([A-Za-z]{2,})", r"\1 \2", clean)
    clean = re.sub(r"\s+", " ", clean).strip()

    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", clean) if s.strip()]
    fixed_sents: List[str] = []
    for sent in raw_sents:
        if re.search(r"\b(?:sir|madam)\b", sent, flags=re.IGNORECASE) and "అండి" in sent:
            sent = re.sub(r"(?:,?\s*అండి\b|అండి\s*,?)", "", sent)
            sent = re.sub(r"\s+([,.!?])", r"\1", sent)
            sent = re.sub(r"\s{2,}", " ", sent).strip()
        fixed_sents.append(sent)
    return " ".join(fixed_sents).strip()


_BUSINESS_CONNECTION_RULE = (
    "STRICT NO-INVENTION & CONFIRMED-CLAIMS RULE: NEVER invent client counts (like '50+ websites' or '20-30 businesses'), free trials, zero commission, or setup-in-minutes claims UNLESS explicitly marked confirmed in sales_claims.json. "
    "NEVER claim a specific feature belongs to 'the Pro plan' (if asked which features are in Pro vs Advance, say: 'Plan బట్టి features కొంచెం మారుతాయి sir, demo లో మీ business కి ఏ plan సరిపోతుందో exact గా చూపిస్తా.'). "
    "When a customer names any shop or business, connect it naturally to their category benefits and never say 'we haven't done this before'."
)

_BUSY_TIME_EXPR_RE = re.compile(
    r"(?:\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b|రేపు|ఈరోజు|ఈ\s*సాయంత్రం|సాయంత్రం|ఉదయం|మధ్యాహ్నం|రాత్రి|గంట|tomorrow|today|evening|morning|afternoon|night|later\s+at|kal|shaam|subah|baje)",
    re.IGNORECASE,
)

_GLOBAL_STAGE4_REACTION_COUNTER = 0


def _estimate_speech_seconds(text: str) -> float:
    """Estimate spoken Tarun audio seconds (calibrates Telugu vs English tokens at pace=0.96)."""
    clean = (text or "").strip()
    if not clean:
        return 0.0
    words = clean.split()
    total = 0.0
    for w in words:
        if any("\u0C00" <= ch <= "\u0C7F" or "\u0900" <= ch <= "\u097F" for ch in w):
            total += 0.58
        elif re.search(r"\d", w):
            total += 0.65
        else:
            total += 0.40
    sent_breaks = max(0, len(re.findall(r"[.!?।]+", clean)) - 1)
    return round(total + sent_breaks * 0.35, 2)


def extract_business_type_label(text: str) -> Tuple[str, str]:
    """Return (crm_label, natural_spoken_phrase) extracted from customer business reply."""
    clean = (text or "").strip()
    low = clean.lower()
    mapping = [
        (("vegetable", "vegetables", "veggies", "కూరగాయలు", "వెజిటబుల్", "వెజిటేబుల్స్", "సబ్జీ", "सब्जी"), ("Vegetables Shop", "vegetables")),
        (("fruit", "fruits", "పండ్లు"), ("Fruits Shop", "fruits")),
        (("saree", "sarees", "boutique", "బట్టలు", "clothing", "clothes", "garment", "garments", "textile", "apparel", "fashion", "कपड़े"), ("Clothing & Apparel", "clothing")),
        (("kirana", "grocery", "groceries", "కిరాణా", "supermarket", "provision"), ("Grocery / Kirana", "kirana")),
        (("jewel", "jewellery", "jewelry", "1 gram", "gold", "బంగారం", "ज्वेलरी"), ("Jewellery Store", "jewellery")),
        (("bakery", "cake", "sweets", "sweet", "snacks"), ("Bakery & Sweets", "bakery")),
        (("pharmacy", "medical", "medicine", "chemist"), ("Pharmacy / Medical", "medical")),
        (("cosmetic", "cosmetics", "beauty", "कॉस्मेटिक्स"), ("Cosmetics & Beauty", "cosmetics")),
        (("electronic", "electronics", "mobile", "mobiles"), ("Electronics & Mobiles", "electronics")),
        (("footwear", "shoes", "shoe", "chapal"), ("Footwear Store", "footwear")),
        (("furniture", "decor", "gift"), ("Furniture & Decor", "furniture")),
        (("pickle", "spices", "spice", "masala", "food"), ("Food & Spices", "food products")),
    ]
    for kws, label_pair in mapping:
        if any(kw in low for kw in kws):
            return label_pair
    stripped = re.sub(
        r"^(?:మాది|నాది|మాకు|నాకు|మేము|నేను|our|my|i\s+run|we\s+run|we\s+have|it\s+is|a|an)\s+",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(r"\b(?:అండి|sir|madam|చేస్తున్నాము|చేస్తున్నాం|ఉంది|shop|store|business)\b", "", stripped, flags=re.IGNORECASE)
    short_phrase = " ".join(stripped.split()[:3]).strip(" .,!?")
    label = short_phrase.title() if short_phrase else "Retail Business"
    spoken = short_phrase.lower() if short_phrase else "మీ"
    return label, spoken


def extract_website_platform(text: str) -> Optional[str]:
    low = (text or "").lower()
    platforms = [
        ("shopify", "Shopify"),
        ("woocommerce", "WooCommerce"),
        ("wordpress", "WordPress"),
        ("wix", "Wix"),
        ("dukaan", "Dukaan"),
        ("bikayi", "Bikayi"),
        ("magento", "Magento"),
        ("opencart", "OpenCart"),
        ("godaddy", "GoDaddy"),
        ("squarespace", "Squarespace"),
        ("custom", "Custom Website"),
    ]
    for kw, title in platforms:
        if kw in low:
            return title
    return None


def _extract_selling_channels(text: str) -> Optional[str]:
    low = (text or "").lower()
    found: List[str] = []
    if any(k in low for k in ("whatsapp", "వాట్సాప్", "व्हाट्सएप")):
        found.append("WhatsApp")
    if any(k in low for k in ("instagram", "insta", "ఇన్‌స్టా", "इंस्टाग्राम")):
        found.append("Instagram")
    if any(k in low for k in ("shop", "offline", "walk-in", "walk in", "counter", "షాపు", "దుకాణం")):
        found.append("Physical Shop")
    if "online" in low or "website" in low:
        found.append("Website")
    return ", ".join(found) if found else None


_LOCATION_STOPWORDS = {
    "whatsapp", "instagram", "insta", "facebook", "fb", "online", "website", "web",
    "shop", "store", "market", "మార్కెట్", "phone", "call", "chat", "app", "excel",
    "pos", "gst", "billing", "delivery", "stock", "orders", "order", "products",
    "తెలుగు", "english", "hindi", "myshopzzy", "platform", "business",
}
_KNOWN_LOCATION_RE = re.compile(
    r"\b(kukatpally|madhapur|gachibowli|hyderabad|secunderabad|kondapur|miyapur|ameerpet|"
    r"dilshuknagar|lb\s*nagar|uppal|manikonda|banjara\s*hills|jubilee\s*hills|kphb|"
    r"vijayawada|visakhapatnam|vizag|guntur|tirupati|warangal|karimnagar|khammam|"
    r"nizamabad|rajahmundry|nellore|kakinada|kurnool|anantapur|bangalore|bengaluru|chennai)\b",
    re.IGNORECASE,
)


def get_or_init_call_state(
    call_memory: Optional[Dict[str, Any]],
    *,
    customer_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Maintain one authoritative call_state object shared across stages, LLM prompts, templates, and fallbacks."""
    state: Dict[str, Any] = {} if call_memory is None else call_memory.setdefault("call_state", {})
    defaults: Dict[str, Any] = {
        "enquiry_confirmed": None,
        "free_now": None,
        "callback_time": None,
        "demo_status": "not_offered",
        "demo_datetime": None,
        "plan_interest": None,
        "purchase_intent": "none",
        "name": _extract_clean_customer_name(customer_name) if customer_name else None,
        "phone_confirmed": bool((call_memory or {}).get("phone_confirmed")),
        "last_question_asked": None,
        "call_language": None,
        "phrases_used": [],
    }
    for k, dv in defaults.items():
        if k not in state:
            state[k] = list(dv) if isinstance(dv, list) else dv
    return sync_call_state(call_memory, customer_name=customer_name)


def sync_call_state(
    call_memory: Optional[Dict[str, Any]],
    *,
    customer_profile: Optional[Dict[str, Any]] = None,
    customer_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Synchronize call_state & unified customer_profile across demo_state, demo_booking, and replies."""
    if call_memory is None:
        return {
            "enquiry_confirmed": None,
            "free_now": None,
            "callback_time": None,
            "demo_status": "not_offered",
            "demo_datetime": None,
            "plan_interest": None,
            "purchase_intent": "none",
            "name": _extract_clean_customer_name(customer_name) if customer_name else None,
            "phone_confirmed": False,
            "last_question_asked": None,
            "call_language": None,
            "phrases_used": [],
        }
    state = call_memory.setdefault("call_state", {})
    prof = customer_profile if customer_profile is not None else call_memory.get("customer_profile")
    demo_state = str(call_memory.get("demo_state") or "idle")
    state_to_status = {
        "idle": "not_offered",
        "offered": "offered",
        "offered_later_callback": "offered",
        "step_day": "accepted",
        "step_time": "accepted",
        "step_exact_time": "accepted",
        "step_ask_name": "accepted",
        "step_ask_phone": "accepted",
        "step_phone_name": "accepted",
        "step_confirm_new_phone": "accepted",
        "step_repeat_booking": "booked",
        "booked": "booked",
        "declined": "declined",
    }
    mapped_status = state_to_status.get(demo_state, "not_offered")
    cur_status = str(state.get("demo_status") or "not_offered")
    rank = {"not_offered": 0, "offered": 1, "declined": 1, "accepted": 2, "booked": 3}
    if rank.get(mapped_status, 0) >= rank.get(cur_status, 0):
        state["demo_status"] = mapped_status
    elif cur_status in {"accepted", "booked"} and demo_state == "idle":
        call_memory["demo_state"] = "booked" if cur_status == "booked" else "step_day"
        call_memory["demo_offered"] = True

    booking = call_memory.get("demo_booking") or {}
    if booking.get("spoken_day_date") or booking.get("spoken_time_natural"):
        dt_str = f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip()
        if dt_str:
            state["demo_datetime"] = dt_str
            if isinstance(prof, dict):
                prof["demo_datetime"] = dt_str
    elif "demo_datetime" not in state:
        state["demo_datetime"] = None

    name_cand = (
        booking.get("name")
        or (prof or {}).get("name")
        or state.get("name")
        or _extract_clean_customer_name(customer_name or call_memory.get("customer_first_name"))
    )
    if name_cand:
        state["name"] = name_cand
        if isinstance(prof, dict) and not prof.get("name"):
            prof["name"] = name_cand
    elif "name" not in state:
        state["name"] = None

    state["phone_confirmed"] = bool(state.get("phone_confirmed") or call_memory.get("phone_confirmed"))
    if state.get("plan_interest") == "none":
        state["plan_interest"] = None
    elif "plan_interest" not in state:
        state["plan_interest"] = None
    if not state.get("purchase_intent"):
        state["purchase_intent"] = "none"

    for mkey in ("enquiry_confirmed", "free_now", "callback_time"):
        if mkey in call_memory and call_memory[mkey] is not None:
            state[mkey] = call_memory[mkey]
        elif isinstance(prof, dict) and prof.get(mkey) is not None:
            state[mkey] = prof[mkey]
            call_memory[mkey] = prof[mkey]
        elif mkey not in state:
            state[mkey] = None

    used_qs = list(call_memory.get("used_questions") or [])
    if used_qs:
        state["last_question_asked"] = used_qs[-1]
    elif "last_question_asked" not in state:
        state["last_question_asked"] = None
    if not state.get("call_language") and call_memory.get("booking_language"):
        state["call_language"] = call_memory["booking_language"]

    if isinstance(prof, dict):
        prof["enquiry_confirmed"] = state.get("enquiry_confirmed")
        prof["free_now"] = state.get("free_now")
        prof["callback_time"] = state.get("callback_time")
        prof["plan_interest"] = state.get("plan_interest")
        prof["purchase_intent"] = state.get("purchase_intent", "none")
        prof["demo_status"] = state.get("demo_status", "not_offered")
        prof["demo_datetime"] = state.get("demo_datetime")
        prof["phone_confirmed"] = bool(state.get("phone_confirmed"))
        if not prof.get("phrases_used") and (call_memory.get("used_reactions") or used_qs):
            prof["phrases_used"] = list(dict.fromkeys([*(call_memory.get("used_reactions") or []), *used_qs]))
        state["phrases_used"] = list(prof.get("phrases_used") or [])
    return state


def _extract_plan_interest(text: str, default_plan: Optional[str] = None) -> Optional[str]:
    low = (text or "").lower()
    if any(k in low for k in ("international", "usd", "multi-currency", "9,599", "9599")):
        return "international"
    if any(k in low for k in ("advance", "అడ్వాన్స్", "2,999", "2999")):
        return "advance"
    if any(k in low for k in ("pro", "ప్రో", "1,999", "1999", "one thousand nine hundred")):
        return "pro"
    if any(k in low for k in ("ఈ plan", "ఈ ప్లాన్", "same plan", "that plan", "this plan")):
        return default_plan if default_plan in {"pro", "advance", "international"} else "pro"
    return None


_BUYING_SIGNAL_RE = re.compile(
    r"(?:నచ్చింది|నచ్చిందండి|continue\s*(?:అవుదాం|అవుదామా|అవుతా|చేద్దాం|cheddam)|"
    r"(?:ఈ\s*(?:plan|ప్లాన్)|pro|advance|international|subscription|అది|ఇది)\s*(?:[A-Za-z\u0C00-\u0C7F]+\s+){0,2}(?:తీసుకుంటాను|తీసుకుంటా|తీసుకుందాం|కొంటాను|కొందాం)|"
    r"కొంటాను|కొందాం|start\s*(?:చేద్దాం|చేస్తా|cheddam)|"
    r"(?:pro|advance|international)\s*(?:తో|plan\s*తో|కావాలి|చాలు)|"
    r"\b(?:go\s+ahead|want\s+to\s+buy|ready\s+to\s+buy|subscribe|take\s+(?:this|the|pro|advance)\s+plan|continue\s+with)\b|"
    r"अच्छा\s*लगा|लेना\s*है|खरीदना\s*है|शुरू\s*करते\s*हैं)",
    re.IGNORECASE,
)


def _is_buying_signal(text: str, *, call_state: Optional[Dict[str, Any]] = None) -> bool:
    clean = (text or "").strip()
    low = clean.lower()
    if not clean:
        return False
    # Never misread 'WhatsApp ద్వారా orders తీసుకుంటాను' as buying a plan
    if any(k in low for k in ("whatsapp", "instagram", "orders", "ఆర్డర్", "ద్వారా", "through")) and not any(
        k in low for k in ("plan", "ప్లాన్", "pro", "advance", "international", "నచ్చింది")
    ):
        return False
    if _BUYING_SIGNAL_RE.search(clean):
        return True
    # Allow bare 'తీసుకుంటాను' after a plan/price was already discussed
    if (call_state or {}).get("purchase_intent") == "interested" and re.search(r"తీసుకుంటా(?:ను)?|తీసుకుందాం", clean):
        return True
    return False


def get_or_init_customer_profile(
    call_memory: Optional[Dict[str, Any]],
    *,
    customer_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Return persistent per-call unified memory dict matching Section 5 schema."""
    base: Dict[str, Any] = {} if call_memory is None else call_memory.setdefault("customer_profile", {})
    defaults: Dict[str, Any] = {
        "enquiry_confirmed": None,
        "free_now": None,
        "callback_time": None,
        "name": _extract_clean_customer_name(customer_name) if customer_name else None,
        "business_type": None,
        "location": None,
        "has_website": None,
        "website_platform": None,
        "sales_channels": [],
        "orders_per_day": None,
        "has_physical_shop": None,
        "main_problem": None,
        "product_count": None,
        "needs_pos": None,
        "needs_delivery": None,
        "interest_level": "unknown",
        "questions_asked": [],
        "objections": [],
        "plan_interest": None,
        "purchase_intent": "none",
        "demo_status": "not_offered",
        "demo_datetime": None,
        "phone_confirmed": False,
        "phrases_used": [],
    }
    for k, dv in defaults.items():
        if k not in base or (base[k] is None and isinstance(dv, list)):
            base[k] = list(dv) if isinstance(dv, list) else dv
    if not base.get("name") and customer_name:
        clean_nm = _extract_clean_customer_name(customer_name)
        if clean_nm:
            base["name"] = clean_nm
    return base


def _normalize_sales_channel(val: str) -> Optional[str]:
    low = (val or "").strip().lower()
    if not low:
        return None
    if any(k in low for k in ("whatsapp", "వాట్సాప్", "व्हाट्सएप")):
        return "WhatsApp"
    if any(k in low for k in ("instagram", "insta", "ఇన్‌స్టా", "इंस्टाग्राम")):
        return "Instagram"
    if any(k in low for k in ("shop", "offline", "physical", "store", "walk", "counter", "షాపు", "దుకాణం")):
        return "shop"
    if any(k in low for k in ("website", "web", "online store", "shopify", "woocommerce", "wordpress")):
        return "website"
    return "other"


def _quick_extract_profile_updates(
    text: str,
    existing: Optional[Dict[str, Any]] = None,
    *,
    awaiting_website: bool = False,
) -> Dict[str, Any]:
    """Zero-latency multilingual heuristic extractor capturing multiple facts from one customer sentence."""
    clean = (text or "").strip()
    low = clean.lower()
    updates: Dict[str, Any] = {}
    if not clean:
        return updates

    m_name = re.search(
        r"(?:నా\s*పేరు|పేరు|my\s+name\s+is|this\s+is|i\s+am)\s+([A-Za-z\u0C00-\u0C7F]{2,20})",
        clean,
        re.IGNORECASE,
    )
    if m_name:
        cand = m_name.group(1).strip()
        if cand.lower() not in _GENERIC_CALLER_NAMES and cand.lower() not in {"tarun", "priya", "sir", "madam"}:
            updates["name"] = cand

    if _DISCOVERY_BUSINESS_RE.search(clean) or any(
        k in low for k in ("shop ఉంది", "store ఉంది", "business ఉంది", "షాప్ ఉంది", "షాపు ఉంది")
    ):
        biz_label, _ = extract_business_type_label(clean)
        if biz_label and biz_label != "Retail Business":
            updates["business_type"] = biz_label

    if any(k in low for k in ("shop", "store", "dukaan", "dukan", "షాపు", "షాప్", "దుకాణం", "physical")):
        if not ("online store" in low and "shop" not in low.replace("myshopzzy", "")):
            updates["has_physical_shop"] = True

    m_city = _KNOWN_LOCATION_RE.search(clean)
    if m_city:
        updates["location"] = m_city.group(1).strip().title()

    platform = extract_website_platform(clean)
    if platform:
        updates["website_platform"] = platform
        updates["has_website"] = "yes"
    elif _DISCOVERY_WEBSITE_NO_RE.search(clean) or (
        ("website" in low or "వెబ్" in low) and any(k in low for k in ("లేదు", "లేదండి", "no", "not yet", "లేవు", "नहीं"))
    ) or (
        awaiting_website
        and re.match(r"^\s*(?:లేదు|లేదండి|లేవు|లేవండి|కాదండి|కాదు|no+|nope|not\s+yet|नहीं)(?:$|\s|[,.\?!।])", clean, re.IGNORECASE)
    ):
        updates["has_website"] = "no"
    elif _DISCOVERY_WEBSITE_YES_RE.search(clean):
        updates["has_website"] = "yes"

    channels: List[str] = []
    if any(k in low for k in ("whatsapp", "వాట్సాప్", "व्हाट्सएप")):
        channels.append("WhatsApp")
    if any(k in low for k in ("instagram", "insta", "ఇన్‌స్టా", "इंस्टाग्राम")):
        channels.append("Instagram")
    if any(
        k in low
        for k in (
            "shop ఉంది", "shop లో", "store ఉంది", "store లో", "physical shop",
            "walk-in", "walk in", "offline", "షాపు లో", "దుకాణంలో", "కిరాణా షాప్",
        )
    ):
        channels.append("shop")
    if updates.get("has_website") == "yes" or (existing and existing.get("has_website") == "yes" and "website" in low):
        channels.append("website")
    if channels:
        updates["sales_channels"] = list(dict.fromkeys(channels))

    m_ord = re.search(r"\b(\d{1,5}\+?)\s*(?:orders?|ఆర్డర్లు)\b", low)
    if m_ord:
        updates["orders_per_day"] = m_ord.group(1)
        updates["product_count"] = m_ord.group(1)
    else:
        for t_word, t_num in (("పది", "10"), ("ఇరవై", "20"), ("ముప్పై", "30"), ("నలభై", "40"), ("యాభై", "50"), ("అరవై", "60"), ("డెబ్బై", "70"), ("ఎనభై", "80"), ("తొంభై", "90"), ("వంద", "100")):
            if t_word in low and any(w in low for w in ("order", "orders", "delivery", "deliveries", "రోజూ", "రోజు")):
                updates["orders_per_day"] = t_num
                updates["product_count"] = t_num
                break
        m_cnt = re.search(r"\b(\d{1,5}\+?)\s*(?:products|items|varieties|skus|రకాలు|ప్రొడక్ట్స్)\b", low)
        if not m_cnt:
            m_cnt = re.search(r"(\d{1,5})\s*(?:వరకు|ఉంటాయి|products)", low)
        if not m_cnt:
            m_cnt = re.search(r"(\d{1,4})\s*(?:మందికి|దాకా\s*messages)", low)
        if m_cnt:
            updates["product_count"] = m_cnt.group(1)

    if any(k in low for k in ("pos", "billing", "bill ", "bills", "gst", "counter", "receipt", "బిల్", "బిల్లింగ్")):
        updates["needs_pos"] = True
    if any(k in low for k in ("delivery", "shipping", "courier", "shiprocket", "shipmozo", "డెలివరీ", "పంప")):
        updates["needs_delivery"] = True

    problem_hits: List[str] = []
    if any(k in low for k in ("manage", "reply", "చాలా messages", "టైం పట్ట", "time అంతా", "టైం అంతా", "చెప్పడానికే", "rates చెప్ప", "lists చూసి", "కష్ట", "time సరిపో", "manual", "miss")):
        problem_hits.append("Managing manual orders/messages")
    if any(k in low for k in ("stock", "inventory", "స్టాక్")):
        problem_hits.append("Stock/inventory tracking")
    if any(k in low for k in ("billing", "pos", "gst", "బిల్")):
        problem_hits.append("Shop billing/POS")
    if any(k in low for k in ("orders తక్కువ", "sales తక్కువ", "low orders", "traffic", "customers రావడం")):
        problem_hits.append("Need more online orders")
    if any(k in low for k in ("delivery", "shipping", "డెలివరీ")):
        problem_hits.append("Order delivery management")
    if problem_hits:
        updates["main_problem"] = ", ".join(dict.fromkeys(problem_hits))

    if any(k in low for k in ("వద్దు", "interest లేదు", "not interested", "అక్కర్లేదు", "నहीं")):
        updates["interest_level"] = "low"
        updates["objections"] = ["Not interested / declined"]
    elif any(k in low for k in ("price ఎక్కువ", "costly", "expensive", "రేటు ఎక్కువ", "బడ్జెట్", "ఆలోచించి", "instagram చాలు")):
        updates["interest_level"] = "medium"
        objs = []
        if any(k in low for k in ("price", "cost", "expensive", "రేటు", "బడ్జెట్")):
            objs.append("Price concern")
        if "ఆలోచించి" in low or "think" in low:
            objs.append("Wants time to think")
        if "instagram" in low and ("చాలు" in low or "enough" in low):
            objs.append("Selling on Instagram already")
        if objs:
            updates["objections"] = objs
    elif any(k in low for k in ("demo", "డెమో", "price", "ధర", "ఎంత", "బాగుంది", "సూపర్", "interested", "start")):
        updates["interest_level"] = "high"

    if "?" in clean or _KB_INQUIRY_CUE_RE.search(clean) or any(k in low for k in ("price", "ఎంత", "ఎలా", "features", "pos", "delivery")):
        updates["questions_asked"] = [clean[:120]]

    return updates


_NON_PERSON_NAME_WORDS = {
    "shop", "store", "business", "vegetables", "vegetable", "fruits", "fruit",
    "grocery", "kirana", "saree", "sarees", "clothing", "clothes", "boutique",
    "fresh", "foods", "food", "online", "madi", "naadi", "nenu", "traders",
    "mart", "enterprises", "company", "myshopzzy", "customer", "visitor",
    "whatsapp", "instagram", "website", "kukatpally", "hyderabad", "telangana",
}


def _is_plausible_person_name(val: Any) -> bool:
    s = re.sub(r"\s+", " ", str(val or "").strip())
    if not s or len(s) < 2 or len(s.split()) > 2:
        return False
    tokens = [re.sub(r"[^a-z\u0c00-\u0c7f]", "", w.lower()) for w in s.split()]
    if any(t in _NON_PERSON_NAME_WORDS for t in tokens if t):
        return False
    return True


def _merge_customer_profile(profile: Dict[str, Any], updates: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge extracted fields without overwriting known values with null/unknown."""
    if not updates:
        return profile
    for key in (
        "name", "business_type", "location", "website_platform",
        "main_problem", "orders_per_day", "product_count", "demo_datetime", "callback_time",
    ):
        val = updates.get(key)
        if isinstance(val, str):
            val = val.strip()
        if val and str(val).lower() not in {"null", "none", "unknown", "n/a", ""}:
            if key == "name" and not _is_plausible_person_name(val):
                continue
            profile[key] = val

    hw = str(updates.get("has_website") or "").strip().lower()
    if hw in {"yes", "no"}:
        profile["has_website"] = hw
    if profile.get("website_platform"):
        profile["has_website"] = "yes"

    for bkey in ("enquiry_confirmed", "free_now", "has_physical_shop", "needs_pos", "needs_delivery", "phone_confirmed"):
        if updates.get(bkey) is True or updates.get(bkey) is False:
            profile[bkey] = updates[bkey]

    il = str(updates.get("interest_level") or "").strip().lower()
    if il in {"high", "medium", "low"}:
        profile["interest_level"] = il

    raw_ch = updates.get("sales_channels")
    if isinstance(raw_ch, list):
        cur_ch = list(profile.get("sales_channels") or [])
        for ch in raw_ch:
            norm = _normalize_sales_channel(str(ch))
            if norm and norm not in cur_ch:
                cur_ch.append(norm)
        profile["sales_channels"] = cur_ch

    for lkey in ("objections", "questions_asked"):
        raw_lst = updates.get(lkey)
        if isinstance(raw_lst, list):
            cur_l = list(profile.get(lkey) or [])
            for item in raw_lst:
                s = str(item or "").strip()
                if s and s not in cur_l:
                    cur_l.append(s)
            profile[lkey] = cur_l[-10:]

    return profile


def _profile_to_crm_patch(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Convert structured customer profile fields into PostgreSQL Customer CRM patch fields."""
    patch: Dict[str, Any] = {}
    if profile.get("name"):
        patch["customer_name"] = profile["name"]
    if profile.get("business_type"):
        patch["business_type"] = profile["business_type"]
        patch["enquiry_category"] = profile["business_type"]
    if profile.get("sales_channels"):
        disp = [
            "Physical Shop" if ch == "shop" else ("Website" if ch == "website" else ch)
            for ch in profile["sales_channels"]
        ]
        patch["selling_channels"] = ", ".join(dict.fromkeys(disp))
    req_parts: List[str] = []
    if profile.get("location"):
        req_parts.append(f"Location: {profile['location']}")
    if profile.get("website_platform"):
        req_parts.append(f"Existing website platform: {profile['website_platform']}")
    elif profile.get("has_website") == "no":
        req_parts.append("No existing website")
    elif profile.get("has_website") == "yes":
        req_parts.append("Has existing website")
    if profile.get("main_problem"):
        req_parts.append(f"Challenge: {profile['main_problem']}")
    if req_parts:
        patch["business_requirements"] = " | ".join(req_parts)
    if profile.get("demo_datetime"):
        patch["callback_preferred_time"] = profile["demo_datetime"]
    if profile.get("interest_level") == "high":
        patch["lead_status"] = "Hot"
    elif profile.get("interest_level") == "medium":
        patch["lead_status"] = "Warm"
    return patch


async def extract_customer_profile_llm(
    *,
    query: str,
    profile: Dict[str, Any],
    history: List[Dict[str, str]],
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run fast Gemini structured JSON extraction after every customer reply."""
    sys_prompt = (
        "Extract ALL facts mentioned in the customer's latest phone-call reply into JSON. "
        "Customers often reveal multiple facts in one sentence (location, business_type, website status, sales_channels, etc.). "
        "Return ONLY a JSON object with any subset of these keys newly revealed or updated in this reply (omit keys not mentioned): "
        '{"name": str|null, "business_type": str|null, "location": str|null, '
        '"has_website": "yes"|"no"|"unknown", "website_platform": str|null, '
        '"sales_channels": ["shop"|"WhatsApp"|"Instagram"|"website"|"other"], '
        '"orders_per_day": str|null, "has_physical_shop": true|false|null, '
        '"main_problem": str|null, "product_count": str|null, '
        '"needs_pos": true|false|null, "needs_delivery": true|false|null, '
        '"interest_level": "high"|"medium"|"low"|"unknown", '
        '"objections": [str], "demo_datetime": str|null, "questions_asked": [str]}. '
        "IMPORTANT: If customer mentions running a shop/store, include 'shop' in sales_channels. Keep WhatsApp/Instagram exact. Never translate proper nouns."
    )
    recent_ctx = "\n".join(
        f"{t.get('role', 'user')}: {t.get('content', '')}" for t in (history or [])[-2:] if t.get("content")
    )
    payload = (
        f"Existing Profile:\n{json.dumps(profile, ensure_ascii=False)}\n\n"
        f"Recent Turns:\n{recent_ctx}\n\n"
        f"Latest Customer Reply:\n{query}"
    )
    try:
        parsed = await extract_json_gemini(
            system_prompt=sys_prompt,
            user_payload=payload,
            model_override=model_override,
            timeout_seconds=1.4,
            max_tokens=220,
        )
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _resolve_next_sales_goal(
    profile: Dict[str, Any],
    call_memory: Dict[str, Any],
    clean_query: str,
    hon: str,
) -> Tuple[int, str, str]:
    """Compute goal-driven stage (3..6) and directive strictly skipping anything already in profile."""
    biz = profile.get("business_type")
    loc = profile.get("location")
    hw = str(profile.get("has_website") or "unknown").lower()
    platform = profile.get("website_platform")
    channels = list(profile.get("sales_channels") or [])
    problem = profile.get("main_problem")
    orders_day = profile.get("orders_per_day") or profile.get("product_count")
    needs_pos = profile.get("needs_pos")
    needs_delivery = profile.get("needs_delivery")
    claims = load_sales_claims()
    instant_ok = bool((claims.get("instant_website") or {}).get("confirmed", False))

    if not biz:
        return (
            3,
            "GOAL_DISCOVER_BUSINESS",
            f"GOAL (STEP 3): Business type unknown. Reply ONLY with 1 short question asking their business type, e.g. 'థాంక్యూ {hon}. ఇంతకీ మీది ఏ business {hon}?'",
        )

    if hw in {"unknown", "none", ""}:
        ch_note = f" (channels already known: {', '.join(channels)} — DO NOT re-ask)" if channels else ""
        loc_note = f" in {loc} (already known — DO NOT re-ask)" if loc else ""
        return (
            4,
            "GOAL_DISCOVER_WEBSITE",
            f"GOAL (STEP 4): Business={biz}{loc_note}{ch_note}. React in 1 short phrase using their exact details, then ask ONLY whether they already have a website ('మీకు ఇప్పటికే ఏమైనా website ఉందా {hon}?'). STRICTLY NEVER re-ask business_type, location, or channels.",
        )

    if hw == "yes" and not platform:
        return (
            5,
            "GOAL_DISCOVER_WEBSITE_PLATFORM",
            f"GOAL (STEP 4 - WEBSITE PLATFORM): Business={biz} already has a website (DO NOT ask if they have a website). Ask ONLY which platform it is on and whether orders are coming well ({hon}).",
        )

    if hw == "no" and not channels:
        return (
            5,
            "GOAL_DISCOVER_CHANNELS",
            f"GOAL (STEP 4 - ORDERS CHANNEL): Business={biz}, has_website=no are ALREADY KNOWN (NEVER ask about business or website). Ask ONLY how they get orders right now, e.g. 'మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు {hon}, Instagram లోనా, WhatsApp లోనా?'",
        )

    c_state = (call_memory or {}).get("call_state") or {}
    demo_done = c_state.get("demo_status") in {"accepted", "booked", "declined"}
    demo_guard = (
        f" Demo status is '{c_state.get('demo_status')}' — STRICTLY NEVER offer demo again!"
        if demo_done
        else ""
    )

    if not call_memory.get("step5_pitched"):
        call_memory["step5_pitched"] = True
        pitch_phrase = (
            f"మా MyShopzzy లో మీ {biz} కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది {hon}"
            if instant_ok
            else f"మా MyShopzzy లో మీ {biz} కి coding ఏమీ లేకుండా సొంత online website పెట్టుకోవచ్చు {hon}"
        )
        known_parts = [p for p in [f"business={biz}", f"location={loc}" if loc else "", f"has_website={hw}", f"channels={', '.join(channels)}" if channels else ""] if p]
        follow_up = (
            ""
            if (orders_day or problem or "volume" in (call_memory.get("asked_topics") or []))
            else f" Optionally ask 1 short question on orders volume or biggest challenge (NEVER re-ask {', '.join(known_parts)})."
        )
        if not orders_day and not problem:
            call_memory.setdefault("asked_topics", []).append("volume")
        return (
            6,
            "GOAL_PITCH_AND_BENEFIT",
            f"GOAL (STEP 5/6): ALREADY KNOWN ({', '.join(known_parts)}) — NEVER ask any of these again! First react briefly with their exact details (mentioning location/business/channels naturally if new), then say: '{pitch_phrase}' plus ONE matching benefit (WhatsApp/Instagram -> direct website orders in one dashboard; Jewellery -> ten photos + videos + categories; Vegetables/Grocery -> weight variants + one dashboard; Physical shop -> POS billing).{follow_up}{demo_guard}",
        )

    if not problem and not orders_day and needs_pos is None and needs_delivery is None and "volume" not in (call_memory.get("asked_topics") or []):
        call_memory.setdefault("asked_topics", []).append("volume")
        return (
            6,
            "GOAL_DISCOVER_PROBLEM",
            f"GOAL (STEP 6): Business={biz}, channels={', '.join(channels)}, website={hw} are KNOWN — NEVER re-ask! Ask ONLY 1 crisp question about daily orders or what takes most time ({hon}).{demo_guard}",
        )

    return (
        6,
        "GOAL_SOLUTION",
        f"GOAL (STEP 6/7): Business={biz}, location={loc or 'unknown'}, website={hw}, channels={', '.join(channels)}, problem={problem or 'growth'}. Connect 1-2 concrete benefits for their business, NEVER re-ask known facts or use 'Classic view'/'Table view'/'SKU' jargon, and never claim features belong to the Pro plan.{demo_guard}",
    )


def _pick_stage4_business_reaction(
    biz_label: str,
    biz_spoken: str,
    *,
    hon: str,
    call_memory: Optional[Dict[str, Any]] = None,
) -> str:
    global _GLOBAL_STAGE4_REACTION_COUNTER
    _GLOBAL_STAGE4_REACTION_COUNTER += 1
    cat_key = biz_label.lower()
    if "vegetable" in cat_key or "fruit" in cat_key or "grocery" in cat_key or "kirana" in cat_key:
        pool = [
            f"ఓ, {biz_spoken} ఆ, super {hon}!",
            f"చాలా బాగుంది {hon}, fresh {biz_spoken} కి రోజూ మంచి demand ఉంటుంది!",
            f"అవునా {hon}, {biz_spoken} అంటే daily customers ఎక్కువ కదా!",
            f"సూపర్ {hon}, {biz_spoken} కి online orders చాలా బాగా వస్తాయి!",
        ]
    elif "clothing" in cat_key or "saree" in cat_key or "boutique" in cat_key:
        pool = [
            f"ఓ, {biz_spoken} ఆ, చాలా బాగుంది {hon}!",
            f"సూపర్ {hon}, {biz_spoken} కి online లో మంచి craze ఉంది!",
            f"అవునా {hon}, {biz_spoken} shop అయితే photos తో online లో ఇంకా బాగా సేల్ అవుతుంది!",
            f"చాలా మంచిది {hon}, {biz_spoken} కి online store బాగా సెట్ అవుతుంది!",
        ]
    else:
        pool = [
            f"ఓ, {biz_spoken} ఆ, super {hon}!",
            f"చాలా బాగుంది {hon}, {biz_spoken} మంచి business!",
            f"అవునా {hon}, {biz_spoken} కి online store బాగా సెట్ అవుతుంది!",
            f"సూపర్ {hon}, {biz_spoken} లో మంచి scope ఉంది కదా!",
        ]
    used = {str(x).lower() for x in ((call_memory or {}).get("used_reactions") or [])}
    idx = (_GLOBAL_STAGE4_REACTION_COUNTER - 1) % len(pool)
    for offset in range(len(pool)):
        cand = pool[(idx + offset) % len(pool)]
        if cand.lower() not in used:
            return cand
    return pool[idx]


def advance_call_stage_machine(
    *,
    query: str,
    call_memory: Dict[str, Any],
    language: str,
    honorific: str,
    route: str,
    customer_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Keep ONLY greeting + permission fixed; use customer_profile + goal-driven stages from Stage 3 onward."""
    stage = int(call_memory.get("stage", 6))
    clean = (query or "").strip()
    low = clean.lower()
    has_non_ascii = any(ord(ch) > 127 for ch in clean)
    if "booking_language" not in call_memory:
        call_memory["booking_language"] = language
    elif has_non_ascii or len(clean.split()) >= 4:
        call_memory["booking_language"] = language
    language = str(call_memory.get("booking_language") or language)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    en_q = f", {hon}" if hon in {"sir", "madam"} else ""
    hi_h = hon if hon in {"sir", "madam"} else "जी"

    profile = get_or_init_customer_profile(call_memory, customer_name=customer_name)
    awaiting_website = str(call_memory.get("last_goal_label") or "") == "GOAL_DISCOVER_WEBSITE"
    quick_updates = _quick_extract_profile_updates(clean, profile, awaiting_website=awaiting_website)
    _merge_customer_profile(profile, quick_updates)
    if profile.get("business_type"):
        call_memory["business_type"] = profile["business_type"]
    if profile.get("website_platform"):
        call_memory["website_platform"] = profile["website_platform"]
    if profile.get("has_website") == "yes":
        call_memory["stage4_has_website"] = True
    elif profile.get("has_website") == "no":
        call_memory["stage4_has_website"] = False

    if stage >= 6:
        return None

    is_wrong_number = any(w in low for w in ("wrong number", "రాంగ్ నంబర్", "తప్పు నంబర్", "गलत नंबर"))
    is_decline = is_wrong_number or route == "polite_decline" or any(
        p in low for p in ("not interested", "no interest", "don't call", "do not call", "వద్దు", "ఇంట్రెస్ట్ లేదు")
    )
    is_busy = route == "polite_busy" or any(
        p in low
        for p in (
            "busy", "బిజీ", "later", "తర్వాత", "time లేదు", "టైమ్ లేదు", "కుదరదు",
            "meeting", "driving", "call later", "free గా లేను", "not now", "व्यस्त",
        )
    )
    does_not_remember = bool(_ENQUIRY_NOT_REMEMBERED_RE.search(clean))
    has_question = bool(
        "?" in clean
        or _KB_INQUIRY_CUE_RE.search(clean)
        or any(k in low for k in ("ఎక్కడి నుంచి", "ఎవరు", "who is calling", "which company", "क्या काम", "कौन बोल", "features", "feature", "ఫీచర్స్", "price", "ఎంత"))
    )

    if is_wrong_number:
        call_memory["stage"] = 6
        return {
            "mode": "scripted",
            "stage": 1,
            "stage_label": "STAGE_1_WRONG_NUMBER",
            "reply": (
                f"Sorry {hon}, wrong number, thank you."
                if language == "English"
                else (f"Sorry {hi_h}, गलत नंबर लग गया।" if language == "Hindi" else f"Sorry {hon}, disturb చేసినందుకు. Thank you!")
            ),
            "call_ended": True,
            "crm_patch": {"follow_up_status": "Wrong Number", "call_outcome": "Wrong Number"},
        }

    if is_decline:
        call_memory["stage"] = 6
        return {
            "mode": "scripted",
            "stage": 2 if stage <= 2 else stage,
            "stage_label": f"STAGE_{min(stage, 2)}_NOT_INTERESTED",
            "reply": (
                f"No problem{en_q}, thank you for your time. Have a nice day!"
                if language == "English"
                else (
                    f"कोई बात नहीं {hi_h}, समय देने के लिए धन्यवाद। आपका दिन शुभ हो!"
                    if language == "Hindi"
                    else f"పర్లేదు {hon}, మీ time ఇచ్చినందుకు thanks. Have a nice day!"
                )
            ),
            "call_ended": True,
            "crm_patch": {"follow_up_status": "Not Interested", "call_outcome": "Not Interested"},
        }

    if call_memory.get("awaiting_callback_time"):
        call_memory["awaiting_callback_time"] = False
        call_memory["stage"] = 6
        cb_raw = re.sub(r"(?:\s*(?:call\s*(?:me)?|చేయండి|చెయ్యండి|కాల్\s*చేయండి))+\s*[.!?।]*$", "", clean, flags=re.IGNORECASE).strip()
        cb_time = cb_raw.rstrip(".!?।") or "మీరు చెప్పిన time"
        profile["callback_time"] = cb_time
        call_memory["callback_time"] = cb_time
        cb_suffix = "" if cb_time.endswith(("కి", "కు", "లో")) else " కి"
        cb_reply = (
            f"Sure{en_q}, I will call you back at {cb_time}. Thank you!"
            if language == "English"
            else (
                f"ठीक है {hi_h}, मैं आपको {cb_time} call करूँगा। Thank you!"
                if language == "Hindi"
                else f"సరే {hon}, {cb_time}{cb_suffix} తప్పకుండా call చేస్తా. Thank you!"
            )
        )
        return {
            "mode": "scripted",
            "stage": 2,
            "stage_label": "STAGE_2_CALLBACK_CONFIRMED",
            "reply": cb_reply,
            "call_ended": True,
            "crm_patch": {
                "callback_preferred_time": cb_time,
                "follow_up_status": "Callback Requested",
                "call_outcome": "Callback Scheduled",
            },
        }

    # STAGE 1 -> Instagram reel enquiry check
    if stage <= 1:
        if is_busy:
            profile["free_now"] = False
            call_memory["free_now"] = False
            if _BUSY_TIME_EXPR_RE.search(clean):
                cb_t = clean.rstrip(".!?।")
                profile["callback_time"] = cb_t
                call_memory["callback_time"] = cb_t
                call_memory["stage"] = 6
                return {
                    "mode": "scripted",
                    "stage": 2,
                    "stage_label": "STAGE_2_CALLBACK_CONFIRMED",
                    "reply": f"సరే {hon}, మీరు చెప్పిన time కి తప్పకుండా call చేస్తా. Thank you!",
                    "call_ended": True,
                    "crm_patch": {"callback_preferred_time": cb_t, "follow_up_status": "Callback Requested"},
                }
            call_memory["stage"] = 2
            call_memory["awaiting_callback_time"] = True
            busy_ask = (
                f"No problem{en_q}. When would you be free? I will call you back then."
                if language == "English"
                else (
                    f"कोई बात नहीं {hi_h}। आप कब free रहेंगे? मैं तभी call करूँगा।"
                    if language == "Hindi"
                    else f"పర్లేదు {hon}, ఎప్పుడు free గా ఉంటారు? అప్పుడే call చేస్తా."
                )
            )
            return {
                "mode": "scripted",
                "stage": 2,
                "stage_label": "STAGE_2_BUSY_ASK_TIME",
                "reply": busy_ask,
                "call_ended": False,
                "crm_patch": {"follow_up_status": "Busy"},
            }

        volunteered = bool(
            profile.get("business_type")
            or profile.get("location")
            or profile.get("sales_channels")
            or profile.get("has_website") not in {None, "unknown"}
        )
        if not volunteered:
            explicit_no_enquiry = does_not_remember or bool(
                re.match(r"^\s*(?:no+|nope|లేదండి|లేదు|కాదండి|కాదు|नहीं)(?:$|\s|[,.\?!।])", clean, re.IGNORECASE)
            )
            if explicit_no_enquiry:
                profile["enquiry_confirmed"] = False
                call_memory["enquiry_confirmed"] = False
                call_memory["stage"] = 2
                no_enq_reply = (
                    f"No problem{en_q}, we help shops set up their own online store. Can we talk for two minutes?"
                    if language == "English"
                    else (
                        f"कोई बात नहीं {hi_h}, हम shops के लिए अपना online store बनाते हैं। क्या दो मिनट बात कर सकते हैं?"
                        if language == "Hindi"
                        else f"పర్లేదు {hon}, మేము shops కి సొంత online store చేసి ఇస్తాం. ఒక two minutes మాట్లాడొచ్చా?"
                    )
                )
                return {
                    "mode": "scripted",
                    "stage": 2,
                    "stage_label": "STAGE_1_NOT_REMEMBERED_PERMISSION",
                    "reply": no_enq_reply,
                    "call_ended": False,
                    "crm_patch": _profile_to_crm_patch(profile) or None,
                }

            profile["enquiry_confirmed"] = True
            call_memory["enquiry_confirmed"] = True
            call_memory["stage"] = 2
            s2_q = (
                f"Can we talk for two minutes right now{en_q}, are you free?"
                if language == "English"
                else (
                    f"क्या अभी दो मिनट बात कर सकते हैं {hi_h}, क्या आप free हैं?"
                    if language == "Hindi"
                    else f"ఇప్పుడు ఒక two minutes మాట్లాడొచ్చా {hon}, free గా ఉన్నారా?"
                )
            )
            if has_question and not _SHORT_ACK_ONLY_RE.match(clean):
                return {
                    "mode": "early_question",
                    "stage": 2,
                    "stage_label": "STAGE_2_PERMISSION",
                    "return_question": s2_q,
                }
            return {
                "mode": "scripted",
                "stage": 2,
                "stage_label": "STAGE_2_PERMISSION",
                "reply": s2_q,
                "call_ended": False,
                "crm_patch": _profile_to_crm_patch(profile) or None,
            }
        profile["enquiry_confirmed"] = True
        call_memory["enquiry_confirmed"] = True
        profile["free_now"] = True
        call_memory["free_now"] = True
        stage = 2

    # STAGE 2 -> busy/question checks, then Step 3 (or skip already-known profile steps)
    if stage == 2:
        if is_busy:
            profile["free_now"] = False
            call_memory["free_now"] = False
            if _BUSY_TIME_EXPR_RE.search(clean):
                cb_t = clean.rstrip(".!?।")
                profile["callback_time"] = cb_t
                call_memory["callback_time"] = cb_t
                call_memory["stage"] = 6
                return {
                    "mode": "scripted",
                    "stage": 2,
                    "stage_label": "STAGE_2_CALLBACK_CONFIRMED",
                    "reply": f"సరే {hon}, {cb_t} కి తప్పకుండా call చేస్తా. Thank you!",
                    "call_ended": True,
                    "crm_patch": {
                        "callback_preferred_time": cb_t,
                        "follow_up_status": "Callback Requested",
                        "call_outcome": "Callback Scheduled",
                    },
                }
            call_memory["awaiting_callback_time"] = True
            busy_ask2 = (
                f"No problem{en_q}. When would you be free? I will call you back then."
                if language == "English"
                else (
                    f"कोई बात नहीं {hi_h}। आप कब free रहेंगे? मैं तभी call करूँगा।"
                    if language == "Hindi"
                    else f"పర్లేదు {hon}, ఎప్పుడు free గా ఉంటారు? అప్పుడే call చేస్తా."
                )
            )
            return {
                "mode": "scripted",
                "stage": 2,
                "stage_label": "STAGE_2_BUSY_ASK_TIME",
                "reply": busy_ask2,
                "call_ended": False,
                "crm_patch": {"follow_up_status": "Busy"},
            }

        has_biz_already = bool(profile.get("business_type") or profile.get("location") or profile.get("sales_channels"))
        if has_question and not has_biz_already and not _SHORT_ACK_ONLY_RE.match(clean):
            s2_q = (
                f"Can we talk for two minutes{en_q}?"
                if language == "English"
                else (f"क्या हम दो मिनट बात कर सकते हैं {hi_h}?" if language == "Hindi" else f"ఇప్పుడు ఒక two minutes మాట్లాడొచ్చా {hon}?")
            )
            return {
                "mode": "early_question",
                "stage": 2,
                "stage_label": "STAGE_2_PERMISSION",
                "return_question": s2_q,
            }
        profile["free_now"] = True
        call_memory["free_now"] = True
        if not profile.get("business_type") and not has_question:
            call_memory["stage"] = 3
            s3_reply = (
                f"Thank you{en_q}. What kind of business do you run?"
                if language == "English"
                else (
                    f"धन्यवाद {hi_h}। वैसे आपका कौन सा business है?"
                    if language == "Hindi"
                    else f"థాంక్యూ {hon}. ఇంతకీ మీది ఏ business {hon}?"
                )
            )
            return {
                "mode": "scripted",
                "stage": 3,
                "stage_label": "STAGE_3_BUSINESS",
                "reply": s3_reply,
                "call_ended": False,
                "crm_patch": _profile_to_crm_patch(profile) or None,
            }

    if is_busy and stage in {3, 4}:
        call_memory["stage"] = 2
        call_memory["awaiting_callback_time"] = True
        return {
            "mode": "scripted",
            "stage": 2,
            "stage_label": "STAGE_2_BUSY_ASK_TIME",
            "reply": f"పర్లేదు {hon}. మీకు ఎప్పుడు free గా ఉంటుంది? అప్పుడే call చేస్తాను.",
            "call_ended": False,
            "crm_patch": {"follow_up_status": "Busy"},
        }

    if stage >= 3 and (
        route in {"company_specific", "follow_up_company", "mixed", "human_transfer"}
        or _EXPLAIN_MODE_RE.search(clean)
        or _DEMO_EXPLICIT_ASK_RE.search(clean)
        or (
            _CLEAR_DEMO_AGREEMENT_RE.match(clean)
            and (call_memory.get("demo_offered") or int(call_memory.get("features_explained_count", 0)) >= 1)
        )
    ):
        call_memory["stage"] = 6
        return None

    goal_stage, goal_label, goal_directive = _resolve_next_sales_goal(profile, call_memory, clean, hon)
    call_memory["stage"] = goal_stage
    call_memory["last_goal_label"] = goal_label
    return {
        "mode": "goal_guided",
        "stage": goal_stage,
        "stage_label": goal_label,
        "goal_directive": goal_directive,
        "customer_profile": dict(profile),
        "crm_patch": _profile_to_crm_patch(profile) or None,
        "call_ended": False,
    }


_WEEKDAY_PATTERNS: Tuple[Tuple[int, Tuple[str, ...]], ...] = (
    (0, ("monday", "mon", "సోమవారం", "सोमवार")),
    (1, ("tuesday", "tue", "tues", "మంగళవారం", "मंगलवार")),
    (2, ("wednesday", "wed", "బుధవారం", "बुधवार")),
    (3, ("thursday", "thu", "thurs", "గురువారం", "गुरुवार")),
    (4, ("friday", "fri", "శుక్రవారం", "शुक्रवार")),
    (5, ("saturday", "sat", "శనివారం", "शनिवार")),
    (6, ("sunday", "sun", "ఆదివారం", "रविवार")),
)

_TELUGU_HOUR_WORDS: Dict[str, int] = {
    "ఒకటి": 1, "one": 1,
    "రెండు": 2, "two": 2,
    "మూడు": 3, "three": 3,
    "నాలుగు": 4, "four": 4,
    "ఐదు": 5, "five": 5,
    "ఆరు": 6, "six": 6,
    "ఏడు": 7, "seven": 7,
    "ఎనిమిది": 8, "eight": 8,
    "తొమ్మిది": 9, "nine": 9,
    "పది": 10, "ten": 10,
    "పదకొండు": 11, "eleven": 11,
    "పన్నెండు": 12, "twelve": 12,
}

_DEMO_EXPLICIT_ASK_RE = re.compile(
    r"(?:\bdemo\b|డెమో|డెమో\s*చూపి|డెమో\s*చూడ|book\s*(?:a\s*)?demo|schedule\s*(?:a\s*)?demo|चूसा|डेमो|"
    r"arrange\s*(?:చేయండి|చెయ్యండి|cheyandi|please)|చూపించండి)",
    re.IGNORECASE,
)

_DEMO_INTEREST_RE = re.compile(
    r"(?:^\s*(?:super|nice|good|ok(?:ay)?|interested|how\s+to\s+start|sign\s*up|subscribe|take\s+(?:this|pro|advance))\b|"
    r"(?:^|\s)(?:బాగుంది|చాలా\s*బాగుంది|సూపర్|సరే|ఓకే|ఇంట్రెస్ట్\s*ఉంది|start\s*చేయాలి|start\s*చెయ్యాలి|ఎలా\s*start|ఎలా\s*తీసుకోవాలి)(?:$|\s|[,.?!]))",
    re.IGNORECASE,
)

_DEMO_PRICE_INTEREST_RE = re.compile(
    r"(?:\b(price|pricing|cost|plan|plans|pro\s+plan|advance\s+plan|subscription)\b|ధర|రేటు|ఎంత|ప్రైస్)",
    re.IGNORECASE,
)

_BOOKING_YES_RE = re.compile(
    r"(?:^\s*(?:yes+|yeah+|yep|sure|ok(?:ay)?|fine|right|definitely|haan+|ji)\b|"
    r"(?:^|\s)(?:హా+|అవును|అవునండి|సరే|ఓకే|తప్పకుండా|చూస్తాను|చూస్తానండి|చూద్దాం|చూపించండి|చేయండి|చెయ్యండి)(?:$|\s|[,.?!])|"
    r"చూస్తాను\s*sir|call\s*చేయండి|ఓకే\s*sir)",
    re.IGNORECASE,
)

_BOOKING_NO_RE = re.compile(
    r"(?:\b(no|nope|not\s+now|later|busy|don'?t\s+want|no\s+thanks|next\s+week)\b|"
    r"వద్దు|అక్కర్లేదు|తర్వాత|కుదరదు|ఇంట్రెస్ట్\s*లేదు|नहीं|बाद\s*में)",
    re.IGNORECASE,
)


def _get_ist_now(now_ist: Optional[datetime] = None) -> datetime:
    tz = ZoneInfo(settings.DEMO_TIMEZONE or "Asia/Kolkata")
    if now_ist is not None:
        return now_ist if now_ist.tzinfo else now_ist.replace(tzinfo=tz)
    return datetime.now(tz)


def resolve_demo_day_ist(
    text: str,
    *,
    now_ist: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Parse customer day expression using Asia/Kolkata today and enforce Monday-Saturday slots."""
    now = _get_ist_now(now_ist)
    today = now.date()
    low = (text or "").strip().lower()
    resolved: Optional[date] = None

    if any(k in low for k in ("ఎల్లుండి", "ఎల్లుండా", "day after tomorrow", "day after", "parso")):
        resolved = today + timedelta(days=2)
    elif any(k in low for k in ("రేపు", "రేపా", "tomorrow", "kal")):
        resolved = today + timedelta(days=1)
    elif re.search(r"ఈ\s*రోజు|\btoday\b|\baaj\b", low):
        resolved = today
    else:
        for target_wd, names in _WEEKDAY_PATTERNS:
            if any(re.search(rf"(?:^|\b|\s){re.escape(n)}(?:\b|\s|$)", low) or n in low for n in names if not n.isascii() or len(n) >= 3):
                # Avoid matching short 'sun'/'mon' substrings inside unrelated words; re-check word boundary for ascii
                matched = False
                for n in names:
                    if n.isascii():
                        if re.search(rf"\b{re.escape(n)}\b", low):
                            matched = True
                            break
                    elif n in low:
                        matched = True
                        break
                if matched:
                    delta = (target_wd - today.weekday()) % 7
                    if delta == 0 and "next" in low:
                        delta = 7
                    resolved = today + timedelta(days=delta)
                    break

    if resolved is None:
        return {"status": "unrecognized"}

    if resolved.weekday() >= 6:  # Sunday
        mon = resolved + timedelta(days=1)
        tue = resolved + timedelta(days=2)
        return {
            "status": "outside_days",
            "date": resolved,
            "weekday": resolved.strftime("%A"),
            "nearest_options": [
                (mon, f"{mon.strftime('%A')}, {mon.day} {mon.strftime('%B')}"),
                (tue, f"{tue.strftime('%A')}, {tue.day} {tue.strftime('%B')}"),
            ],
        }

    _te_weekdays = {
        0: "సోమవారం",
        1: "మంగళవారం",
        2: "బుధవారం",
        3: "గురువారం",
        4: "శుక్రవారం",
        5: "శనివారం",
        6: "ఆదివారం",
    }
    te_wd = _te_weekdays.get(resolved.weekday(), resolved.strftime("%A"))
    is_today = resolved == today
    is_tomorrow = resolved == (today + timedelta(days=1))
    is_day_after = resolved == (today + timedelta(days=2))
    if is_today:
        spoken_nat = f"ఈరోజు {te_wd}"
    elif is_tomorrow:
        spoken_nat = f"రేపు {te_wd}"
    elif is_day_after:
        spoken_nat = f"ఎల్లుండి {te_wd}"
    else:
        spoken_nat = f"{te_wd}, {resolved.day} {resolved.strftime('%B')}"

    return {
        "status": "valid",
        "date": resolved,
        "iso_date": resolved.isoformat(),
        "weekday": resolved.strftime("%A"),
        "weekday_te": te_wd,
        "is_today": is_today,
        "is_tomorrow": is_tomorrow,
        "date_label": f"{resolved.day} {resolved.strftime('%B')}",
        "spoken_day_date": spoken_nat,
    }


def resolve_demo_time_ist(
    text: str,
    *,
    target_date: Optional[date] = None,
    now_ist: Optional[datetime] = None,
    honorific: str = "sir",
    language: str = "Telugu",
) -> Dict[str, Any]:
    """Parse exact or vague customer time expressions and enforce DEMO_HOURS (10:00-19:00)."""
    now = _get_ist_now(now_ist)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    low = (text or "").strip().lower()
    is_morning = any(k in low for k in ("morning", "ఉదయం", "పొద్దున", "మొర్నింగ్", "am", "subah", "సుబహ్"))
    is_afternoon = any(k in low for k in ("afternoon", "మధ్యాహ్నం", "lunch తర్వాత", "after lunch", "dopahar"))
    is_evening = any(k in low for k in ("evening", "సాయంత్రం", "ఈవినింగ్", "night", "రాత్రి", "pm", "shaam", "शाम"))

    hr: Optional[int] = None
    minute: int = 0

    m_num = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", low)
    if m_num:
        cand_hr = int(m_num.group(1))
        cand_min = int(m_num.group(2) or 0)
        ampm = (m_num.group(3) or "").lower()
        if 0 <= cand_hr <= 23 and 0 <= cand_min <= 59:
            hr = cand_hr
            minute = cand_min
            if ampm == "pm" and 1 <= hr <= 11:
                hr += 12
            elif ampm == "am" and hr == 12:
                hr = 0
    if hr is None:
        for w_tok, w_hr in _TELUGU_HOUR_WORDS.items():
            if w_tok.isascii():
                if re.search(rf"\b{re.escape(w_tok)}\b", low):
                    hr = w_hr
                    break
            elif w_tok in low:
                hr = w_hr
                break

    if hr is None:
        if is_evening:
            if language == "English":
                p = "Around what time in the evening works best for you?"
            elif language == "Hindi":
                p = "शाम को कितने बजे call करना सही रहेगा?"
            else:
                p = f"సాయంత్రం ఎన్ని గంటలకు free గా ఉంటారు {hon}?"
            return {"status": "vague", "period": "evening", "prompt_suffix": p}
        if is_afternoon:
            if language == "English":
                p = "What time in the afternoon works best for you?"
            elif language == "Hindi":
                p = "दोपहर को कितने बजे call करना सही रहेगा?"
            else:
                p = f"మధ్యాహ్నం ఎన్ని గంటలకు convenient గా ఉంటుంది {hon}?"
            return {"status": "vague", "period": "afternoon", "prompt_suffix": p}
        if is_morning:
            if language == "English":
                p = "What time after 10 in the morning works for you?"
            elif language == "Hindi":
                p = "सुबह 10 के बाद कितने बजे call करना सही रहेगा?"
            else:
                p = f"ఉదయం 10 తర్వాత ఎన్ని గంటలకు call చేయమంటారు {hon}?"
            return {"status": "vague", "period": "morning", "prompt_suffix": p}
        return {"status": "unrecognized"}

    # Disambiguate bare 12-hour value using period or 10:00-19:00 business context
    if not m_num or not (m_num.group(3)):
        if (is_evening or is_afternoon) and 1 <= hr <= 11:
            hr += 12
        elif is_morning and hr == 12:
            hr = 0
        elif not is_morning and 1 <= hr <= 7:
            hr += 12

    start_h = int(getattr(settings, "DEMO_START_HOUR", 10))
    end_h = int(getattr(settings, "DEMO_END_HOUR", 19))

    if hr < start_h:
        p = (
            "Our demos start after 10 AM—what time after 10 works for you?"
            if language == "English"
            else (
                "हमारे demo सुबह 10 के बाद शुरू होते हैं, उसके बाद किस time पर बात कर सकते हैं?"
                if language == "Hindi"
                else f"మా demo calls morning 10 తర్వాత start అవుతాయి {hon}. 10 తర్వాత మీకు ఏ time బాగుంటుంది?"
            )
        )
        return {
            "status": "outside_hours",
            "hour": hr,
            "minute": minute,
            "nearest_prompt": p,
        }
    if hr >= end_h:
        p = (
            "Our demo team is available till 7 PM—what time before 7 works for you?"
            if language == "English"
            else (
                "हमारी demo team शाम 7 बजे तक available रहती है, 7 से पहले किस time call करूं?"
                if language == "Hindi"
                else f"మా demo team evening 7 వరకే ఉంటారు {hon}. 7 లోపు ఏ time కి call చేయమంటారు?"
            )
        )
        return {
            "status": "outside_hours",
            "hour": hr,
            "minute": minute,
            "nearest_prompt": p,
        }

    slot_dt_time = dt_time(hr, minute)
    if target_date is not None and target_date == now.date() and slot_dt_time <= now.time():
        if now.hour + 1 < end_h:
            return {
                "status": "past_today",
                "nearest_prompt": f"ఆ time దాటింది {hon}. ఈరోజు ఇంకేదైనా time చూద్దామా, లేక ఇంకో రోజు పెట్టుకుందామా?",
            }
        return {
            "status": "past_today",
            "nearest_prompt": f"ఈరోజు demo timings అయిపోయాయి {hon}. మీకు ఇంకే రోజు convenient గా ఉంటుంది?",
        }

    disp_h = hr - 12 if hr > 12 else (12 if hr == 0 else hr)
    ampm_lbl = "PM" if hr >= 12 else "AM"
    time_label = f"{disp_h}:{minute:02d} {ampm_lbl}"
    min_suffix = f":{minute:02d}" if minute else ""
    if hr < 12:
        spoken_time_nat = f"ఉదయం {disp_h}{min_suffix}"
    elif hr < 16:
        spoken_time_nat = f"మధ్యాహ్నం {disp_h}{min_suffix}"
    else:
        spoken_time_nat = f"సాయంత్రం {disp_h}{min_suffix}"
    return {
        "status": "valid",
        "hour": hr,
        "minute": minute,
        "time_24h": f"{hr:02d}:{minute:02d}",
        "time_label": time_label,
        "spoken_time_natural": spoken_time_nat,
    }


def format_phone_for_tts(raw_phone: str) -> Tuple[str, str]:
    """Return (clean_10_digit_str, digit_by_digit_grouped_speech)."""
    digits = re.sub(r"\D", "", raw_phone or "")
    if len(digits) > 10:
        digits = digits[-10:]
    if len(digits) < 10:
        grouped = " ".join(list(digits))
        return digits, grouped
    first_half = " ".join(digits[:5])
    second_half = " ".join(digits[5:])
    return digits, f"{first_half}, {second_half}"


def _extract_customer_name_correction(text: str) -> Optional[str]:
    m = re.search(
        r"(?:నా\s*పేరు|పేరు|my\s+name\s+is|i\s+am|call\s+me|ఇది|కాదు[, ]*)\s+([A-Za-z\u0C00-\u0C7F]{2,24}(?:\s+[A-Za-z\u0C00-\u0C7F]{2,24})?)",
        (text or "").strip(),
        re.IGNORECASE,
    )
    if not m:
        return None
    cand = re.sub(r"\b(?:గారు|sir|madam|అండి|అని)\b", "", m.group(1), flags=re.IGNORECASE).strip()
    if cand.lower() in _GENERIC_CALLER_NAMES or cand.lower() in {"కాదు", "లేదు", "number"}:
        return None
    return cand


_GLOBAL_DEMO_PROMPT_COUNTER = 0


def _pick_natural_demo_variant(pool: List[str], call_memory: Dict[str, Any]) -> str:
    global _GLOBAL_DEMO_PROMPT_COUNTER
    _GLOBAL_DEMO_PROMPT_COUNTER += 1
    used_qs = {str(x).strip().lower() for x in (call_memory.get("used_questions") or []) if x}
    unused = [p for p in pool if p.strip().lower() not in used_qs]
    candidates = unused or pool
    idx = (_GLOBAL_DEMO_PROMPT_COUNTER - 1) % len(candidates)
    return candidates[idx]


def _get_demo_booking_step_prompt(
    demo_state: str,
    *,
    hon: str,
    booking: Dict[str, Any],
    call_memory: Dict[str, Any],
    customer_name: Optional[str] = None,
    language: str = "Telugu",
) -> str:
    biz = (call_memory.get("business_type") or "business").lower()
    en_tail = f" {hon}" if hon in {"sir", "madam"} else ""
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    if demo_state == "offered":
        if language == "English":
            return _pick_natural_demo_variant(
                [
                    f"If you'd like, I can show a quick demo so you can see how your {biz} website will look live. Shall I arrange that{en_tail}?",
                ],
                call_memory,
            )
        if language == "Hindi":
            return _pick_natural_demo_variant(
                [
                    f"अगर आप चाहें तो एक बार demo दिखा दूँगी कि आपके {biz} की website live कैसी दिखेगी। Arrange कर दूँ {hi_hon}?",
                ],
                call_memory,
            )
        return _pick_natural_demo_variant(
            [
                f"మీకు okay అయితే ఒకసారి demo చూపిస్తా {hon}, మీ {biz} website ఎలా ఉంటుందో live గా చూడొచ్చు. Arrange చేయమంటారా?",
            ],
            call_memory,
        )
    if demo_state == "offered_later_callback":
        return f"పర్లేదు {hon}, మీకు అవసరం అనిపించినప్పుడు ఎప్పుడైనా call చేయండి. Have a nice day!"
    if demo_state == "step_day":
        if language == "English":
            return _pick_natural_demo_variant(
                [
                    f"When are you free{en_tail}? I will call and show you the demo then.",
                ],
                call_memory,
            )
        if language == "Hindi":
            return _pick_natural_demo_variant(
                [
                    f"आप किस time पर free रहेंगे {hi_hon}? तब मैं ही call करके demo दिखा दूँगा।",
                ],
                call_memory,
            )
        return _pick_natural_demo_variant(
            [
                f"మీరు ఏ time కి free గా ఉంటారు {hon}? అప్పుడు నేనే call చేసి demo చూపిస్తా.",
            ],
            call_memory,
        )
    if demo_state == "step_time":
        day_ctx = booking.get("spoken_day_date") or booking.get("weekday") or ""
        if language == "English":
            day_phrase = f" on {day_ctx}" if day_ctx else ""
            return _pick_natural_demo_variant(
                [
                    f"Got it{en_tail}, what time{day_phrase} works for you?",
                    f"Sure{en_tail}, around what time{day_phrase} should our team call you?",
                ],
                call_memory,
            )
        if language == "Hindi":
            day_phrase = f" {day_ctx} को" if day_ctx else ""
            return _pick_natural_demo_variant(
                [
                    f"ठीक है {hi_hon},{day_phrase} किस time पर call करूं?",
                    f"बिल्कुल {hi_hon},{day_phrase} आपको कौन सा time ठीक रहेगा?",
                ],
                call_memory,
            )
        day_phrase = f"{day_ctx} " if day_ctx else ""
        return _pick_natural_demo_variant(
            [
                f"సరే {hon}, {day_phrase}ఎన్ని గంటలకు call చేయమంటారు?",
                f"బాగుంది {hon}, {day_phrase}మీకు ఏ time convenient గా ఉంటుంది?",
                f"ఓకే {hon}, {day_phrase}ఏ time కి schedule చేయమంటారు?",
            ],
            call_memory,
        )
    if demo_state == "step_exact_time":
        if booking.get("exact_time_prompt"):
            return str(booking["exact_time_prompt"])
        if language == "English":
            return "Around what exact time works best for you?"
        return f"దాదాపు ఎన్ని గంటలకు free గా ఉంటారు {hon}?"
    if demo_state == "step_ask_name":
        if language == "English":
            return f"May I know your good name{en_tail}?"
        if language == "Hindi":
            return f"आपका शुभ नाम क्या है {hi_hon}?"
        return f"మీ పేరు ఏంటి {hon}?"
    if demo_state == "step_ask_phone":
        if booking.get("phone"):
            if language == "English":
                return f"Should I call you on this same number{en_tail}?"
            if language == "Hindi":
                return f"क्या मैं इसी number पर call करूं {hi_hon}?"
            return f"ఈ number కే call చేయమంటారా {hon}?"
        if language == "English":
            return f"Which phone number should I call you on{en_tail}?"
        if language == "Hindi":
            return f"किस number पर call करूं {hi_hon}?"
        return f"ఏ number కి call చేయమంటారు {hon}?"
    if demo_state == "step_phone_name":
        raw_name = booking.get("name") or _extract_clean_customer_name(customer_name or call_memory.get("customer_first_name"))
        if raw_name:
            return f"ఈ number కే call చేయమంటారా {hon}? మీ పేరు {raw_name} గారు కదా?"
        return f"మీ పేరు ఏంటి {hon}?"
    if demo_state == "step_confirm_new_phone":
        spoken_ph = booking.get("spoken_phone") or ""
        return f"ఈ number {spoken_ph} కరెక్టే కదా {hon}?"
    if demo_state == "step_repeat_booking":
        disp_name = booking.get("name") or _extract_clean_customer_name(customer_name or call_memory.get("customer_first_name")) or "sir"
        name_part = disp_name if disp_name == "sir" else f"{disp_name} గారు"
        spoken_d = booking.get("spoken_day_date") or ""
        spoken_t = booking.get("spoken_time_natural") or booking.get("time_label") or ""
        if language == "English":
            return f"Okay {disp_name}, I will personally call you on {spoken_d} at {booking.get('time_label', '')} and show the demo. Thank you{en_tail}, talk to you then!"
        if language == "Hindi":
            return f"ठीक है {disp_name}, {spoken_d} {spoken_t} मैं ही call करके demo दिखा दूँगा। Thank you {hi_hon}, फिर बात करते हैं!"
        return f"సరే {name_part}, {spoken_d} {spoken_t} కి నేనే call చేసి demo చూపిస్తా. Thank you {hon}, అప్పుడు మాట్లాడదాం!"
    return ""


def _extract_bare_or_phrased_name(text: str) -> Optional[str]:
    direct = _extract_customer_name_correction(text)
    if direct and _is_plausible_person_name(direct):
        return direct
    clean = re.sub(r"\b(?:గారు|sir|madam|అండి|అని|నేను|నా\s*పేరు|పేరు)\b", "", (text or ""), flags=re.IGNORECASE)
    clean = re.sub(r"[.,!?।]+", " ", clean).strip()
    tokens = [t for t in clean.split() if len(t) >= 2]
    if 1 <= len(tokens) <= 2:
        cand = " ".join(tokens)
        if _is_plausible_person_name(cand):
            return cand.title() if cand.isascii() else cand
    return None


_CLEAR_DEMO_AGREEMENT_RE = re.compile(
    r"^\s*(?:yes+|yeah+|sure|haan+|ఆ+|హా+|అవును|అవునండి|తప్పకుండా|చూస్తాం|చూస్తామండి|చూస్తాను|చూస్తానండి|చూస్తా|చూద్దాం|చూపించండి|చేయండి|చెయ్యండి|arrange\s*చేయండి|పెట్టుకుందాం|"
    r"(?:ఆ|హా|సరే|ఒకే|ok(?:ay)?)\s+(?:చూస్తాం|చూస్తామండి|చూస్తాను|చూస్తానండి|చూస్తా|చూద్దాం|చూపించండి|పెట్టుకుందాం|arrange(?:\s*చేయండి)?|చేయండి|చెయ్యండి))"
    r"(?:\s+(?:sir|madam|అండి|please|demo|చూస్తాం|చూస్తాను|చూస్తానండి|చూస్తా|చూద్దాం|చూపించండి|arrange\s*చేయండి|పెట్టుకుందాం|చేయండి|చెయ్యండి))*\s*[.!?।]*$",
    re.IGNORECASE,
)


def advance_demo_booking_machine(
    *,
    query: str,
    call_memory: Dict[str, Any],
    language: str,
    honorific: str,
    route: str,
    customer_name: Optional[str] = None,
    customer_phone: Optional[str] = None,
    now_ist: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """Deterministic Demo & Buying-Signal controller backed by the single authoritative call_state."""
    call_state = get_or_init_call_state(call_memory, customer_name=customer_name)
    demo_state = str(call_memory.get("demo_state") or "idle")
    demo_status = str(call_state.get("demo_status") or "not_offered")
    clean = (query or "").strip()
    low = clean.lower()

    # Anchor call language once Telugu/Hindi/English is established so short English phrases never trigger English fallback
    anchored_lang = call_state.get("call_language") or call_memory.get("booking_language")
    if anchored_lang in SUPPORTED_LANGUAGES:
        language = str(anchored_lang)
    else:
        call_state["call_language"] = language
        call_memory["booking_language"] = language

    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    booking = call_memory.setdefault("demo_booking", {})
    if not booking.get("name"):
        clean_nm = _extract_clean_customer_name(customer_name or call_memory.get("customer_first_name") or call_state.get("name"))
        if clean_nm:
            booking["name"] = clean_nm
    if not booking.get("phone") and customer_phone:
        booking["phone"] = customer_phone

    is_closing_thanks = bool(
        re.search(r"\b(?:thank\s*you|thanks|bye|ok\s*bye)\b|ధన్యవాదాలు|థాంక్స్", low)
    )
    has_question = bool(
        "?" in clean
        or _KB_INQUIRY_CUE_RE.search(clean)
        or any(
            k in low
            for k in (
                "ఎంత సేపు", "how long", "charge", "free నా", "trial", "commission", "gst",
                "features", "feature", "ఫీచర్స్", "ఎలా", "ఏంటి", "ఏమిటి", "ఏమేం", "దేనికి", "ఎందుకు",
                "price", "pricing", "cost", "plan", "plans",
            )
        )
    )
    is_negated = bool(_BOOKING_NO_RE.search(clean)) or any(n in low for n in ("నచ్చలేదు", "వద్దు"))
    is_buying_signal = (
        not is_negated
        and demo_status in {"not_offered", "offered"}
        and _is_buying_signal(clean, call_state=call_state)
    )

    if is_buying_signal:
        plan_key = _extract_plan_interest(clean, call_state.get("plan_interest")) or "pro"
        plan_disp = {"pro": "Pro plan", "advance": "Advance plan", "international": "International plan"}[plan_key]
        plan_crm = {"pro": "Pro Plan", "advance": "Advance Plan", "international": "International Plan"}[plan_key]
        call_state["plan_interest"] = plan_key
        call_state["purchase_intent"] = "ready_to_buy"
        call_state["demo_status"] = "accepted"
        call_memory["stage"] = max(int(call_memory.get("stage", 6)), 6)
        call_memory["demo_offered"] = True
        call_memory["demo_state"] = "step_day"
        day_inline = resolve_demo_day_ist(clean, now_ist=now_ist)
        if day_inline.get("status") == "valid":
            booking["date"] = day_inline["date"]
            booking["iso_date"] = day_inline["iso_date"]
            booking["weekday"] = day_inline["weekday"]
            booking["date_label"] = day_inline["date_label"]
            booking["spoken_day_date"] = day_inline["spoken_day_date"]
            booking["is_today"] = bool(day_inline.get("is_today"))
            booking["is_tomorrow"] = bool(day_inline.get("is_tomorrow"))
            call_memory["demo_state"] = "step_time"
            time_inline = resolve_demo_time_ist(clean, target_date=day_inline["date"], now_ist=now_ist, honorific=hon, language=language)
            if time_inline.get("status") == "valid":
                booking["time_label"] = time_inline["time_label"]
                booking["time_24h"] = time_inline["time_24h"]
                booking["spoken_time_natural"] = time_inline["spoken_time_natural"]
                sync_call_state(call_memory)
                if not booking.get("name"):
                    call_memory["demo_state"] = "step_ask_name"
                    reply_txt = f"Super {hon}! {plan_disp} తో start చేద్దాం. మీ పేరు ఏంటి {hon}?"
                elif not call_memory.get("phone_confirmed"):
                    call_memory["demo_state"] = "step_ask_phone"
                    reply_txt = f"Super {hon}! {plan_disp} తో start చేద్దాం. ఏ number కి call చేయమంటారు {hon}?"
                else:
                    call_memory["demo_state"] = "step_repeat_booking"
                    reply_txt = _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language)
                sync_call_state(call_memory)
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "BUYING_SIGNAL_READY",
                    "reply": reply_txt,
                    "call_ended": False,
                    "crm_patch": {"recommended_plan": plan_crm, "lead_status": "Hot", "follow_up_status": "Interested"},
                }
        sync_call_state(call_memory)
        if language == "English":
            buy_reply = f"Great! Let us get started with the {plan_disp}. I will personally call you for setup and payment details. What time works best?"
        elif language == "Hindi":
            buy_reply = f"बहुत बढ़िया {hon}! {plan_disp} से start करते हैं। Setup और payment details के लिए मैं खुद call करके help करूंगा। आपको कौन सा time ठीक रहेगा?"
        else:
            buy_reply = f"Super {hon}! {plan_disp} తో start చేద్దాం. Setup, payment details కోసం నేనే మీకు call చేసి help చేస్తా. మీకు ఏ time convenient?"
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "BUYING_SIGNAL_READY",
            "reply": buy_reply,
            "call_ended": False,
            "crm_patch": {"recommended_plan": plan_crm, "lead_status": "Hot", "follow_up_status": "Interested"},
        }

    # Never offer demo again once booked or declined; answer questions directly and end warmly on thanks
    if demo_state == "booked" or demo_status == "booked":
        call_memory["demo_state"] = "booked"
        call_state["demo_status"] = "booked"
        new_digits_booked = re.sub(r"\D", "", clean)
        if len(new_digits_booked) >= 10:
            norm_digits, grouped = format_phone_for_tts(new_digits_booked)
            booking["phone"] = norm_digits
            booking["spoken_phone"] = grouped
            call_memory["phone_confirmed"] = True
            call_state["phone_confirmed"] = True
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
                "call_ended": False,
                "crm_patch": {
                    "customer_phone": norm_digits,
                    "callback_preferred_time": call_state.get("demo_datetime") or f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                    "follow_up_status": "Demo Scheduled",
                    "call_outcome": "Demo Scheduled",
                    "lead_status": "Hot",
                },
            }
        if has_question:
            return None
        disp_name = booking.get("name") or _extract_clean_customer_name(customer_name or call_memory.get("customer_first_name"))
        name_part = f"{disp_name} గారు" if disp_name else hon
        rel_day = "రేపు " if booking.get("is_tomorrow") else ("ఈరోజు " if booking.get("is_today") else "అప్పుడు ")
        if is_closing_thanks or len(clean.split()) <= 4:
            if language == "English":
                bye_txt = f"Thank you {disp_name or hon}, talk to you soon!"
            elif language == "Hindi":
                bye_txt = f"Thank you {disp_name or hon}, फिर बात करते हैं!"
            else:
                bye_txt = f"Thank you {name_part}, {rel_day}మాట్లాడదాం!"
            plan_map = {"pro": "Pro Plan", "advance": "Advance Plan", "international": "International Plan"}
            crm_p = {
                "callback_preferred_time": call_state.get("demo_datetime") or "",
                "follow_up_status": "Demo Scheduled",
                "call_outcome": "Demo Scheduled",
                "lead_status": "Hot",
            }
            if call_state.get("plan_interest") in plan_map:
                crm_p["recommended_plan"] = plan_map[call_state["plan_interest"]]
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_6_END",
                "reply": bye_txt,
                "call_ended": True,
                "crm_patch": crm_p,
            }
        dt_str = call_state.get("demo_datetime") or f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip()
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_ALREADY_BOOKED",
            "reply": f"సరే {hon}, మీ call {dt_str} కి confirm అయ్యింది. అప్పుడు మాట్లాడదాం!" if language == "Telugu" else f"Alright {hon}, your call is already confirmed for {dt_str}.",
            "call_ended": False,
        }

    if demo_state == "declined" or int(call_memory.get("stage", 6)) < 6:
        return None

    def _next_after_time(prefix_ack: str = "") -> Dict[str, Any]:
        if not booking.get("name"):
            call_memory["demo_state"] = "step_ask_name"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_ASK_NAME",
                "reply": (prefix_ack + " " if prefix_ack else "") + _get_demo_booking_step_prompt("step_ask_name", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
                "call_ended": False,
            }
        if call_memory.get("require_phone_confirmation") and not call_memory.get("phone_confirmed"):
            call_memory["demo_state"] = "step_ask_phone"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_ASK_PHONE",
                "reply": (prefix_ack + " " if prefix_ack else "") + _get_demo_booking_step_prompt("step_ask_phone", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
                "call_ended": False,
            }
        call_memory["demo_state"] = "booked"
        call_state["demo_status"] = "booked"
        sync_call_state(call_memory)
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
            "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
            "call_ended": False,
            "crm_patch": {
                "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                "follow_up_status": "Demo Scheduled",
                "call_outcome": "Demo Scheduled",
                "lead_status": "Hot",
            },
        }

    # 1. Idle -> check trigger to offer or start booking (never assume yes or push demo with price)
    if demo_state == "idle":
        explicit_demo = bool(_DEMO_EXPLICIT_ASK_RE.search(clean)) and not has_question
        features_done = int(call_memory.get("features_explained_count", 0)) >= 1
        interest_expr = bool(_DEMO_INTEREST_RE.search(clean)) and len(clean.split()) <= 5 and not has_question

        if explicit_demo:
            call_memory["demo_offered"] = True
            day_res = resolve_demo_day_ist(clean, now_ist=now_ist)
            if day_res.get("status") == "valid":
                booking["date"] = day_res["date"]
                booking["iso_date"] = day_res["iso_date"]
                booking["weekday"] = day_res["weekday"]
                booking["date_label"] = day_res["date_label"]
                booking["spoken_day_date"] = day_res["spoken_day_date"]
                booking["is_today"] = bool(day_res.get("is_today"))
                booking["is_tomorrow"] = bool(day_res.get("is_tomorrow"))
                time_res = resolve_demo_time_ist(
                    clean,
                    target_date=day_res["date"],
                    now_ist=now_ist,
                    honorific=hon,
                    language=language,
                )
                if time_res.get("status") == "valid":
                    booking["time_label"] = time_res["time_label"]
                    booking["time_24h"] = time_res["time_24h"]
                    booking["spoken_time_natural"] = time_res["spoken_time_natural"]
                    return _next_after_time(f"సరే {hon}, {day_res['spoken_day_date']} {time_res['spoken_time_natural']} కి నోట్ చేసుకున్నాను.")
                call_memory["demo_state"] = "step_time"
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_2_TIME",
                    "reply": _get_demo_booking_step_prompt("step_time", hon=hon, booking=booking, call_memory=call_memory, language=language),
                    "call_ended": False,
                }
            call_memory["demo_state"] = "step_day"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "reply": "తప్పకుండా! " + _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }

        if not call_memory.get("demo_offered") and features_done and interest_expr:
            call_memory["demo_offered"] = True
            call_memory["demo_state"] = "offered"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_OFFER",
                "reply": _get_demo_booking_step_prompt("offered", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }
        return None

    # 2. Offered -> answer questions FIRST without assuming "Okay" means yes!
    if demo_state == "offered":
        if has_question:
            # Caller asked a question ("Okay, features ఏంటి?"): do NOT count as agreement; answer FIRST!
            call_memory["demo_state"] = "idle"
            call_memory["demo_offered"] = False
            call_state["demo_status"] = "not_offered"
            return None
        if _BOOKING_NO_RE.search(clean):
            call_memory["demo_state"] = "offered_later_callback"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_OFFER_DECLINED_ASK_LATER",
                "reply": _get_demo_booking_step_prompt("offered_later_callback", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }
        day_inline = resolve_demo_day_ist(clean, now_ist=now_ist)
        if day_inline.get("status") == "valid":
            booking["date"] = day_inline["date"]
            booking["iso_date"] = day_inline["iso_date"]
            booking["weekday"] = day_inline["weekday"]
            booking["date_label"] = day_inline["date_label"]
            booking["spoken_day_date"] = day_inline["spoken_day_date"]
            booking["is_today"] = bool(day_inline.get("is_today"))
            booking["is_tomorrow"] = bool(day_inline.get("is_tomorrow"))
            time_inline = resolve_demo_time_ist(clean, target_date=day_inline["date"], now_ist=now_ist, honorific=hon, language=language)
            if time_inline.get("status") == "valid":
                booking["time_label"] = time_inline["time_label"]
                booking["time_24h"] = time_inline["time_24h"]
                booking["spoken_time_natural"] = time_inline["spoken_time_natural"]
                return _next_after_time(f"సరే {hon}, {day_inline['spoken_day_date']} {time_inline['spoken_time_natural']} కి నోట్ చేసుకున్నాను.")
            call_memory["demo_state"] = "step_time"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_2_TIME",
                "reply": _get_demo_booking_step_prompt("step_time", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }
        if _CLEAR_DEMO_AGREEMENT_RE.match(clean) or _DEMO_EXPLICIT_ASK_RE.search(clean) or (
            _SHORT_ACK_ONLY_RE.match(clean) and any(k in low for k in ("సరే", "ఓకే", "హా", "yes", "sure"))
        ):
            call_memory["demo_state"] = "step_day"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "reply": _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }
        # Unclear response -> do NOT assume yes; respond naturally and offer later
        call_memory["demo_state"] = "idle"
        call_memory["demo_offered"] = False
        call_state["demo_status"] = "not_offered"
        return None

    # 2b. Offered later callback -> if still no, thank & end without pushing!
    if demo_state == "offered_later_callback":
        if _BOOKING_NO_RE.search(clean):
            call_memory["demo_state"] = "declined"
            call_memory["stage"] = 7
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_DECLINED_END",
                "reply": f"పర్లేదు {hon}, మీ time ఇచ్చినందుకు thanks. Have a nice day!",
                "call_ended": True,
                "crm_patch": {"follow_up_status": "Not Interested", "call_outcome": "Declined Demo"},
            }
        if _BOOKING_YES_RE.search(clean):
            call_memory["demo_state"] = "step_day"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "reply": _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }
        call_memory["demo_state"] = "declined"
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_DECLINED_END",
            "reply": f"పర్లేదు {hon}, మీ time ఇచ్చినందుకు thanks. Have a nice day!",
            "call_ended": True,
        }

    # 3. Step 1 -> Day (answer questions FIRST before reading day)
    if demo_state == "step_day":
        if has_question:
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "return_question": _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language),
            }
        day_res = resolve_demo_day_ist(clean, now_ist=now_ist)
        if day_res.get("status") == "outside_days":
            sunday_reply = (
                "We don't schedule demos on Sunday—which day from Monday to Saturday works for you?"
                if language == "English"
                else (
                    "Sunday को demo नहीं होता, Monday से Saturday के बीच कौन सा दिन ठीक रहेगा?"
                    if language == "Hindi"
                    else f"Sunday మాకు demo ఉండదు {hon}, Monday నుంచి Saturday లో ఏ రోజైనా చెప్తారా?"
                )
            )
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_SUNDAY_REJECT",
                "reply": sunday_reply,
                "call_ended": False,
            }
        if day_res.get("status") == "valid":
            booking["date"] = day_res["date"]
            booking["iso_date"] = day_res["iso_date"]
            booking["weekday"] = day_res["weekday"]
            booking["date_label"] = day_res["date_label"]
            booking["spoken_day_date"] = day_res["spoken_day_date"]
            booking["is_today"] = bool(day_res.get("is_today"))
            booking["is_tomorrow"] = bool(day_res.get("is_tomorrow"))
            time_res = resolve_demo_time_ist(
                clean,
                target_date=day_res["date"],
                now_ist=now_ist,
                honorific=hon,
                language=language,
            )
            if time_res.get("status") == "valid":
                booking["time_label"] = time_res["time_label"]
                booking["time_24h"] = time_res["time_24h"]
                booking["spoken_time_natural"] = time_res["spoken_time_natural"]
                sync_call_state(call_memory)
                return _next_after_time(f"సరే {hon}, {day_res['spoken_day_date']} {time_res['spoken_time_natural']} కి నోట్ చేసుకున్నాను.")
            if booking.get("time_24h"):
                sync_call_state(call_memory)
                return _next_after_time()
            call_memory["demo_state"] = "step_time"
            sync_call_state(call_memory)
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_2_TIME",
                "reply": _get_demo_booking_step_prompt("step_time", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }
        time_only = resolve_demo_time_ist(clean, target_date=None, now_ist=now_ist, honorific=hon, language=language)
        if time_only.get("status") == "valid":
            booking["time_label"] = time_only["time_label"]
            booking["time_24h"] = time_only["time_24h"]
            booking["spoken_time_natural"] = time_only["spoken_time_natural"]
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "reply": f"సరే {hon}, {time_only['spoken_time_natural']} కి నోట్ చేసుకున్నాను. ఏ రోజు call చేయమంటారు?",
                "call_ended": False,
            }
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_1_DAY",
            "reply": _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language),
            "call_ended": False,
        }

    # 4. Step 2 / Step 3 -> Time & Exact Time (answer questions FIRST)
    if demo_state in {"step_time", "step_exact_time"}:
        if has_question:
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_EXACT_TIME" if demo_state == "step_exact_time" else "DEMO_STEP_2_TIME",
                "return_question": _get_demo_booking_step_prompt(demo_state, hon=hon, booking=booking, call_memory=call_memory, language=language),
            }
        new_day = resolve_demo_day_ist(clean, now_ist=now_ist)
        if new_day.get("status") == "valid":
            booking["date"] = new_day["date"]
            booking["iso_date"] = new_day["iso_date"]
            booking["weekday"] = new_day["weekday"]
            booking["date_label"] = new_day["date_label"]
            booking["spoken_day_date"] = new_day["spoken_day_date"]
            booking["is_today"] = bool(new_day.get("is_today"))
            booking["is_tomorrow"] = bool(new_day.get("is_tomorrow"))

        time_res = resolve_demo_time_ist(
            clean,
            target_date=booking.get("date"),
            now_ist=now_ist,
            honorific=hon,
            language=language,
        )
        if time_res.get("status") == "outside_hours":
            booking["exact_time_prompt"] = time_res["nearest_prompt"]
            call_memory["demo_state"] = "step_exact_time"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_OUTSIDE_HOURS",
                "reply": time_res["nearest_prompt"],
                "call_ended": False,
            }
        if time_res.get("status") == "past_today":
            booking["exact_time_prompt"] = time_res["nearest_prompt"]
            call_memory["demo_state"] = "step_exact_time"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_PAST_TODAY",
                "reply": time_res["nearest_prompt"],
                "call_ended": False,
            }
        if time_res.get("status") == "vague":
            booking["exact_time_prompt"] = time_res["prompt_suffix"]
            call_memory["demo_state"] = "step_exact_time"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_EXACT_TIME",
                "reply": time_res["prompt_suffix"],
                "call_ended": False,
            }
        if time_res.get("status") == "valid":
            booking["time_label"] = time_res["time_label"]
            booking["time_24h"] = time_res["time_24h"]
            booking["spoken_time_natural"] = time_res["spoken_time_natural"]
            return _next_after_time()
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_3_EXACT_TIME",
            "reply": f"దాదాపు ఎన్ని గంటలకు free గా ఉంటారు {hon}? Morning 10 నుంచి evening 7 మధ్యలో ఎప్పుడైనా ok.",
            "call_ended": False,
        }

    # 5a. Step Ask Name (one question per turn: name first, never re-asked)
    if demo_state == "step_ask_name":
        if has_question:
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_ASK_NAME",
                "return_question": _get_demo_booking_step_prompt("step_ask_name", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
            }
        new_name = _extract_bare_or_phrased_name(clean)
        if new_name:
            booking["name"] = new_name
            call_memory["customer_first_name"] = new_name.split()[0]
            prof = call_memory.setdefault("customer_profile", {})
            prof["name"] = new_name
            new_digits = re.sub(r"\D", "", clean)
            if len(new_digits) >= 10:
                norm_digits, grouped = format_phone_for_tts(new_digits)
                booking["phone"] = norm_digits
                booking["spoken_phone"] = grouped
                call_memory["phone_confirmed"] = True
                call_memory["demo_state"] = "step_repeat_booking"
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                    "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=new_name, language=language),
                    "call_ended": False,
                    "crm_patch": {
                        "customer_name": new_name,
                        "customer_phone": norm_digits,
                        "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                        "follow_up_status": "Demo Scheduled",
                        "call_outcome": "Demo Scheduled",
                        "lead_status": "Hot",
                    },
                }
            if booking.get("phone") and not call_memory.get("require_phone_confirmation"):
                call_memory["phone_confirmed"] = True
                call_memory["demo_state"] = "booked"
                call_state["demo_status"] = "booked"
                sync_call_state(call_memory)
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                    "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=new_name, language=language),
                    "call_ended": False,
                    "crm_patch": {
                        "customer_name": new_name,
                        "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                        "follow_up_status": "Demo Scheduled",
                        "call_outcome": "Demo Scheduled",
                        "lead_status": "Hot",
                    },
                }
            if call_memory.get("require_phone_confirmation"):
                call_memory["demo_state"] = "step_ask_phone"
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_ASK_PHONE",
                    "reply": f"థాంక్యూ {new_name} గారు! " + _get_demo_booking_step_prompt("step_ask_phone", hon=hon, booking=booking, call_memory=call_memory, customer_name=new_name, language=language),
                    "call_ended": False,
                    "crm_patch": {"customer_name": new_name},
                }
            call_memory["demo_state"] = "booked"
            call_state["demo_status"] = "booked"
            sync_call_state(call_memory)
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=new_name, language=language),
                "call_ended": False,
                "crm_patch": {
                    "customer_name": new_name,
                    "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                    "follow_up_status": "Demo Scheduled",
                    "call_outcome": "Demo Scheduled",
                    "lead_status": "Hot",
                },
            }
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_ASK_NAME",
            "reply": _get_demo_booking_step_prompt("step_ask_name", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
            "call_ended": False,
        }

    # 5b. Step Ask Phone (asked ONLY after name; never asks name again)
    if demo_state == "step_ask_phone":
        if has_question:
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_ASK_PHONE",
                "return_question": _get_demo_booking_step_prompt("step_ask_phone", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
            }
        new_digits = re.sub(r"\D", "", clean)
        if len(new_digits) >= 10:
            norm_digits, grouped = format_phone_for_tts(new_digits)
            booking["phone"] = norm_digits
            booking["spoken_phone"] = grouped
            call_memory["phone_confirmed"] = True
            call_memory["demo_state"] = "step_repeat_booking"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
                "call_ended": False,
                "crm_patch": {
                    "customer_phone": norm_digits,
                    "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                    "follow_up_status": "Demo Scheduled",
                    "call_outcome": "Demo Scheduled",
                    "lead_status": "Hot",
                },
            }
        if booking.get("phone") and (_BOOKING_YES_RE.search(clean) or any(k in low for k in ("same", "ఇదే", "ఈ number"))):
            call_memory["phone_confirmed"] = True
            call_memory["demo_state"] = "step_repeat_booking"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
                "call_ended": False,
                "crm_patch": {
                    "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                    "follow_up_status": "Demo Scheduled",
                    "call_outcome": "Demo Scheduled",
                    "lead_status": "Hot",
                },
            }
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_ASK_PHONE",
            "reply": _get_demo_booking_step_prompt("step_ask_phone", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
            "call_ended": False,
        }

    # 5c. Legacy Step 4 compatibility (confirm phone + name)
    if demo_state == "step_phone_name":
        if has_question and not _BOOKING_YES_RE.search(clean):
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_4_PHONE_NAME",
                "return_question": _get_demo_booking_step_prompt("step_phone_name", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name),
            }
        new_digits = re.sub(r"\D", "", clean)
        new_name = _extract_bare_or_phrased_name(clean)
        if new_name:
            booking["name"] = new_name
            call_memory["customer_first_name"] = new_name.split()[0]
        if len(new_digits) >= 10:
            norm_digits, grouped = format_phone_for_tts(new_digits)
            booking["phone"] = norm_digits
            booking["spoken_phone"] = grouped
            call_memory["demo_state"] = "step_repeat_booking"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name),
                "call_ended": False,
                "crm_patch": {"customer_phone": norm_digits, **({"customer_name": booking["name"]} if new_name else {})},
            }
        call_memory["demo_state"] = "step_repeat_booking"
        crm_p: Dict[str, Any] = {
            "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
            "follow_up_status": "Demo Scheduled",
            "call_outcome": "Demo Scheduled",
            "lead_status": "Hot",
        }
        if new_name:
            crm_p["customer_name"] = new_name
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
            "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name),
            "call_ended": False,
            "crm_patch": crm_p,
        }

    # 5d. Confirm repeated digit-by-digit alternate number -> move to Step 5 full repeat-back
    if demo_state == "step_confirm_new_phone":
        if has_question:
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_4_CONFIRM_NEW_PHONE",
                "return_question": _get_demo_booking_step_prompt("step_confirm_new_phone", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name),
            }
        new_digits = re.sub(r"\D", "", clean)
        if len(new_digits) >= 10:
            norm_digits, grouped = format_phone_for_tts(new_digits)
            booking["phone"] = norm_digits
            booking["spoken_phone"] = grouped
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_4_CONFIRM_NEW_PHONE",
                "reply": f"ఓకే {hon}, {grouped} ఈ number కరెక్టే కదా?",
                "call_ended": False,
                "crm_patch": {"customer_phone": norm_digits},
            }
        call_memory["demo_state"] = "step_repeat_booking"
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
            "reply": _get_demo_booking_step_prompt("step_repeat_booking", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name),
            "call_ended": False,
            "crm_patch": {
                "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                "follow_up_status": "Demo Scheduled",
                "call_outcome": "Demo Scheduled",
                "lead_status": "Hot",
                **({"customer_phone": booking["phone"]} if booking.get("phone") else {}),
            },
        }

    # 6. Step 5 -> Step 6 warm closing after confirmation / thank you
    if demo_state == "step_repeat_booking":
        if has_question and not _BOOKING_YES_RE.search(clean):
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_5_REPEAT_BOOKING",
                "return_question": f"ఈ timing ok కదా {hon}?",
            }
        call_memory["demo_state"] = "booked"
        disp_name = booking.get("name") or _extract_clean_customer_name(customer_name or call_memory.get("customer_first_name"))
        name_part = f"{disp_name} గారు" if disp_name else hon
        rel_day = "రేపు " if booking.get("is_tomorrow") else ("ఈరోజు " if booking.get("is_today") else "అప్పుడు ")
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_6_END",
            "reply": f"Thank you {name_part}, {rel_day}మాట్లాడదాం!",
            "call_ended": True,
            "crm_patch": {
                "callback_preferred_time": f"{booking.get('spoken_day_date', '')} {booking.get('spoken_time_natural', '')}".strip(),
                "follow_up_status": "Demo Scheduled",
                "call_outcome": "Demo Scheduled",
                "lead_status": "Hot",
            },
        }

    return None


def _enforce_voice_turn_length(
    text: str,
    *,
    language: str = "Telugu",
    allow_multi_price: bool = False,
    honorific: str = "sir",
    max_sentences: int = 2,
    word_cap: Optional[int] = None,
    allow_closing: bool = False,
    max_audio_seconds: Optional[float] = None,
) -> str:
    """Enforce mode-specific sentence count, word budget, and <=15s audio limit before TTS playback."""
    clean = _sanitize_voice_text_rules(text, honorific=honorific, language=language)
    clean = _strip_generic_followups(clean, allow_closing=allow_closing)
    if not clean:
        return ""
    resolved_cap = (
        int(word_cap)
        if word_cap is not None
        else (20 if allow_multi_price else (16 if language in {"Telugu", "Hindi"} else 18))
    )
    sent_limit = max(1, min(4, int(max_sentences)))
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?।])\s+", clean)
        if s.strip()
    ]
    if not sentences:
        return clean

    kept: List[str] = []
    words_so_far = 0
    for idx, sent in enumerate(sentences):
        if len(kept) >= sent_limit:
            break
        sent_words = len(sent.split())
        candidate_text = " ".join(kept + [sent]).strip()
        if idx == 0:
            kept.append(sent)
            words_so_far += sent_words
            if words_so_far >= resolved_cap or sent_limit == 1:
                break
            if max_audio_seconds is not None and _estimate_speech_seconds(candidate_text) >= max_audio_seconds - 1.5:
                break
            continue
        if max_audio_seconds is not None and _estimate_speech_seconds(candidate_text) > max_audio_seconds:
            break
        if words_so_far + sent_words <= resolved_cap + 2:
            kept.append(sent)
            words_so_far += sent_words
        else:
            break

    trimmed = " ".join(kept).strip()
    if trimmed and trimmed[-1] not in ".!?।":
        last_punc = max(trimmed.rfind("."), trimmed.rfind("?"), trimmed.rfind("!"), trimmed.rfind("।"))
        if last_punc >= max(8, len(trimmed) // 3):
            trimmed = trimmed[: last_punc + 1].strip()
    return trimmed or clean


def _build_call_agent_system_prompt(
    *,
    route: str,
    lang_instruction: str,
    language: str = "English",
    channel: str,
    app_settings: Any,
    identity_verified: bool,
    language_switched: bool = False,
    code_mix_instruction: str = "",
    discovery_guidance: str = "",
    customer_name: Optional[str] = None,
    recent_reactions: Optional[List[str]] = None,
    honorific: str = "sir",
    response_mode: str = "short",
    is_short_ack: bool = False,
    call_memory: Optional[Dict[str, Any]] = None,
    next_explain_part: Optional[Tuple[str, str]] = None,
) -> str:
    clean_cust = _extract_clean_customer_name(customer_name)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    en_hon_comma = f" {hon}," if hon in {"sir", "madam"} else ""
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    honorific_rule = (
        f"HONORIFIC & BANNED OPENING RULE: Address the customer consistently using '{hon}' ('sir' by default, 'madam' if female/woman, 'అండి' if unsure). "
        "STRICTLY NEVER mix 'sir' (or 'madam') and 'అండి' in the SAME sentence. "
        "NEVER say 'నమస్కారం అండి', 'website visitor', 'web visitor', or 'web voice visitor'."
    )

    no_generic_rule = (
        "NO GENERIC CLOSERS: NEVER say 'ఇంకా ఏమైనా కావాలా', 'ఇంకా details కావాలా', 'ఇంకేమైనా కావాలా', 'ఈలోపు ఏమైనా doubts ఉన్నాయా', 'Want more details?', or 'Anything else?' mid-call (use a closing question ONLY at the very end when wrapping up a confirmed call). "
        "Instead, prefer OPEN QUESTIONS that invite the customer to talk rather than yes/no questions. "
        "CRITICAL MEMORY RULE: Never ask back what the customer just told you (e.g. if they said 'manage చేయడం కష్టం / time పోతుంది', agree briefly and show value—do NOT ask 'time పోతుందా?'). Never ask near-duplicate volume questions (orders vs deliveries). "
        "Do NOT offer or book a demo yourself—the workflow triggers demo booking separately. NEVER promise anything about the demo that isn't in Retrieved Context. "
        "Not every turn needs a question—after answering a direct price or factual question clearly, pause for the customer's reaction. "
    )

    if response_mode == "explain":
        claims = load_sales_claims()
        confirmed_extras = [v["text"] for v in claims.values() if v.get("confirmed") and v.get("text")]
        claims_line = f" CONFIRMED CLAIMS YOU MAY USE: {' | '.join(confirmed_extras)}." if confirmed_extras else ""
        mode_rule = (
            "RESPONSE MODE = EXPLAIN MODE (MANDATORY): Answer the caller's question clearly in 3-4 crisp short spoken sentences (NEVER exceed 4 sentences), zero bullet lists or markdown. "
            "Use SPECIFIC real facts from Retrieved Context in spoken words (NEVER digits or ₹): e.g. ten photos plus product videos per item, weight variants (five hundred grams, one kg with price & stock), bulk Excel upload, POS cash/card/UPI/GST, Shiprocket & Shipmozo delivery, coupons, abandoned-cart follow-up, employee permissions, and annual plans (Pro one thousand nine hundred ninety-nine rupees per year, Advance two thousand nine hundred ninety-nine rupees per year, International nine thousand five hundred ninety-nine rupees per year). "
            "Never invent unconfirmed claims (no free trial, no zero/no commission, no setup-in-minutes, no past-client counts). Never say any feature belongs exclusively to the Pro plan."
            f"{claims_line} "
        )
        if next_explain_part:
            _part_key, part_desc = next_explain_part
            mode_rule += (
                f"BIG TOPIC CHUNKING (STRICT): Explain ONLY THIS ONE part right now: {part_desc}. Do NOT mention other parts (no POS/plans unless this part is POS/plans). "
                "Then ask briefly in fresh wording if they want to hear the next part. "
            )
    elif response_mode == "micro" or is_short_ack:
        mode_rule = (
            "RESPONSE MODE = MICRO RHYTHM (MANDATORY): Reply in EXACTLY ONE ultra-short line (STRICT 3 to 4 words MAX, ~1s audio) — a punchy open follow-up question like 'రోజుకి ఎన్ని orders?' or 'మీకు website ఉందా?' or 'ఎక్కువ time దేనికి పోతుంది?'. "
            "Do NOT start with a greeting or reaction (no 'అవునా', 'ఓ', 'Oh nice', 'హా'), no comma clauses, no pitch. Let the customer talk! "
        )
    else:
        mode_rule = (
            "RESPONSE MODE = SHORT MODE (MANDATORY): Keep this turn to 1 or at most 2 crisp spoken sentences (8-14 words total, ~2-3s audio). Zero lists, zero markdown. "
        )

    if language == "Telugu":
        name_hint = (
            f" Caller's name is '{clean_cust}'—use '{clean_cust} గారు' ONLY if not already used in this call."
            if clean_cust and int((call_memory or {}).get("name_used_count", 0)) == 0
            else ""
        )
        lang_rules = (
            f"{mode_rule}{no_generic_rule}"
            "TENGLISH: Keep technical/business terms in English Latin script (shop, business, online, website, order, stock, delivery, billing, plan, demo, price, Instagram, WhatsApp, store, POS, UPI, GST, cash, card, categories, bulk Excel, shipping, tracking, images, dashboard, platform). Never transliterate them into Telugu script. "
            "NEVER mix Hindi/Devanagari words (e.g. संभाल) into Telugu sentences—use Telugu or common English words like 'manage చేస్తున్నారు'. "
            "SPOKEN TELUGU & NO-JARGON RULE: Speak everyday benefits (e.g. 'మీ orders అన్నీ ఒకే dashboard లో కనిపిస్తాయి sir, WhatsApp లో వెతకాల్సిన పని ఉండదు'), NEVER UI jargon like 'Classic view' or 'Table view'. "
            "STRICT WORD & BRAND RULE: NEVER use 'మరియు' (use 'ఇంకా' or commas instead). ALWAYS write 'MyShopzzy' in English Latin script—NEVER write 'మైషాప్‌జీ'. Write prices in words (e.g. 'one thousand nine hundred ninety-nine rupees', 'two thousand nine hundred ninety-nine rupees'), NEVER raw digits like '1,999' or '2,999'. "
            "UNCLEAR PLACES: Never repeat back a garbled or uncertain locality name to the customer. "
            f"REACTIONS: Vary short natural openers or start directly with the answer—NEVER start with 'ఒక్క second' or repeat the same opener."
        )
    elif language == "Hindi":
        name_hint = (
            f" Caller's name is '{clean_cust}'—address them naturally as '{clean_cust} जी' once in a while, never every turn."
            if clean_cust
            else ""
        )
        lang_rules = f"{mode_rule}{no_generic_rule}"
    else:
        name_hint = (
            f" Caller's name is '{clean_cust}'—use their name politely once in a while, never every turn."
            if clean_cust
            else ""
        )
        lang_rules = f"{mode_rule}{no_generic_rule}"

    avoid_items: List[str] = []
    if call_memory:
        if call_memory.get("used_reactions"):
            avoid_items.append(f"reactions already used: {', '.join(call_memory['used_reactions'])}")
        if call_memory.get("used_fillers"):
            avoid_items.append(f"fillers already used: {', '.join(call_memory['used_fillers'])}")
        if call_memory.get("used_questions"):
            avoid_items.append(f"questions already asked (NEVER ask again): {' | '.join(call_memory['used_questions'])}")
    elif recent_reactions:
        avoid_items.append(f"recent reactions: {', '.join(recent_reactions)}")
    avoid_rx = f" DON'T REUSE THESE PHRASES IN THIS CALL: {'; '.join(avoid_items)}." if avoid_items else ""

    c_state = (call_memory or {}).get("call_state") or {}
    call_state_rules = ""
    if c_state:
        prompt_state = {k: v for k, v in c_state.items() if k != "call_language"}
        call_state_rules = f" ACTIVE CALL STATE: {json.dumps(prompt_state, ensure_ascii=False)}."
        if c_state.get("demo_status") in {"accepted", "booked"}:
            call_state_rules += (
                f" DEMO LOCKED ({c_state.get('demo_status')}, datetime={c_state.get('demo_datetime')}): "
                "STRICTLY NEVER offer, ask, or suggest scheduling a demo again!"
            )
        if c_state.get("purchase_intent") == "ready_to_buy":
            call_state_rules += (
                f" READY TO BUY ({c_state.get('plan_interest')}): NEVER pitch a different or more expensive plan and NEVER repeat the price!"
            )

    tone_line = (
        "You are Tarun, a friendly male sales consultant from MyShopzzy (pronounced 'My Shop-zee'), calling a business owner on a real phone call—talk warmly like a colleague from our Hyderabad office, NEVER reading a script. "
        f"{honorific_rule} {lang_rules} "
        f"{_BUSINESS_CONNECTION_RULE} "
        "BANNED PHRASES: NEVER say 'ఒక్క second', 'One second', 'As an AI', 'I'd be happy to assist you', 'Certainly', 'Kindly', 'Great question', 'నమస్కారం అండి', or 'website visitor'."
        f"{call_state_rules}{name_hint}{avoid_rx}"
        if channel in {"telephone", "web"}
        else f"You are Tarun, a friendly MyShopzzy sales consultant speaking naturally in {language}. {honorific_rule} {_BUSINESS_CONNECTION_RULE} Keep replies concise (2 to 3 sentences), asking at most one follow-up question."
    )
    privacy_line = (
        "PRIVACY & CONSENT RULE: Caller identity is NOT verified. Never disclose other customer accounts or ask for card details, OTPs, or passwords, and always ask permission before scheduling a demo or callback."
        if not identity_verified
        else "PRIVACY & CONSENT RULE: Reference only this caller's context, never ask for card details, OTPs, or passwords, and confirm permission before scheduling a callback or demo."
    )
    mix_line = f" {code_mix_instruction.strip()}" if code_mix_instruction and code_mix_instruction.strip() else ""
    discovery_line = f" {discovery_guidance.strip()}" if discovery_guidance and discovery_guidance.strip() else ""
    base = (
        f"{lang_instruction}{mix_line} "
        f"{tone_line} "
        f"{privacy_line} "
    )

    if route == "polite_decline":
        decline_ex = (
            f"If they said wrong number, say 'Sorry {hon}, disturb చేసినందుకు. Thank you!' If not interested, say 'పర్లేదు {hon}, మీ time ఇచ్చినందుకు thanks. Have a nice day!'"
            if language == "Telugu"
            else "Thank them warmly in 1 short line and wish them a nice day without pitching or asking follow-up questions."
        )
        return (
            base
            + f"CUSTOMER DECLINE RULE: {decline_ex} Do NOT pitch features, mention plans, or ask follow-up questions."
        )

    if route == "polite_busy":
        busy_ex = (
            f"'పర్లేదు {hon}. మీకు ఎప్పుడు free గా ఉంటుంది? అప్పుడే call చేస్తాను.'"
            if language == "Telugu"
            else f"'No problem at all{en_hon_comma}! When is a free time for me to call you back?'"
        )
        return (
            base
            + f"BUSY CALLER RULE: Do NOT pitch features or plans right now. Say gently: {busy_ex} and respect their time."
        )

    if route == "ai_identity":
        ai_ex = (
            f"'నేను MyShopzzy నుంచి Tarun AI assistant ని {hon}. కావాలంటే మా team నుంచి ఒకరితో call arrange చేస్తాను.'"
            if language == "Telugu"
            else f"'I am Tarun, MyShopzzy's AI assistant{en_hon_comma}. If you prefer, I can arrange a call from our team.'"
        )
        return (
            base
            + f"AI DISCLOSURE RULE: Answer honestly and warmly in 1-2 short lines: {ai_ex}"
        )

    if route == "human_transfer":
        close_ex = (
            f" 'మా team నుంచి ఒకరు మీకు free demo చూపిస్తారు {hon}. రేపు ఏ time మీకు బాగుంటుంది?' Confirm name, same number, and time warmly when given."
            if language == "Telugu"
            else f" Offer a quick free demo or team callback tomorrow and confirm their convenient time warmly ({hi_hon if language == 'Hindi' else hon})."
        )
        if getattr(app_settings, "human_transfer_enabled", True):
            return (
                base
                + "The customer requested to speak with a human, schedule a free demo, or get a callback. Answer any direct MyShopzzy fact from Retrieved Context briefly if needed, and ask permission warmly (~20-25 words):"
                + close_ex
            )
        return (
            base
            + "The customer requested a human demo or callback. Kindly ask their convenient time tomorrow so our team can call back."
        )

    if route == "greeting":
        return (
            base
            + f"Greet warmly using '{hon}' in one short line matching their language (NEVER say 'నమస్కారం అండి') and ask if you can talk for two minutes ('ఒక two minutes మాట్లాడొచ్చా {hon}?')."
            f"{discovery_line}"
        )

    if route == "clarification":
        clar_ex = (
            f"'సారీ {hon}, సరిగ్గా వినపడలేదు. ఒక్కసారి మళ్ళీ చెప్తారా?'"
            if language == "Telugu"
            else "'Sorry, I didn't catch that clearly—could you please say that once more?'"
        )
        return (
            base
            + f"The caller was brief or unclear. Ask warmly: {clar_ex} or one short business question.{discovery_line}"
        )

    if route == "unknown_company_info":
        unk_ex = (
            f"'ఆ విషయం నేను guess చేసి చెప్పను {hon}. Note చేసుకుని మా team నుంచి confirm చేయిస్తాను.'"
            if language == "Telugu"
            else "'I don't want to guess unverified details—let me note this so our team can confirm it for you. Would you like a callback?'"
        )
        return (
            base
            + "STRICT MYSHOPZZY GROUNDING RULE: UNKNOWN or unverified company details, charges, or custom guarantees are NOT in our knowledge base. Never guess prices, discounts, free domains, GST inclusions, or sales guarantees. "
            f"Reply warmly in ~20 words: {unk_ex}"
        )

    if route == "discovery_reply":
        return (
            base
            + "DISCOVERY RULE: Follow any CALL FLOW STEP below first. Otherwise react briefly, repeat back what they said in a few words, mention 0 pitches until their pain point is clear (or 1-2 relevant features if pain point was shared), and ask ONE logical next question."
            f"{discovery_line}"
        )

    if route in {"company_specific", "follow_up_company"}:
        explain_hint = (
            "Combine 'Spoken Summary:' and 'Complete Reference Details:' from Retrieved Context into a concrete 3-4 sentence answer using exact numbers/features connected to the caller's business. "
            if response_mode == "explain"
            else "Prefer 'Spoken Summary:' from Retrieved Context concisely (1-2 short sentences). "
        )
        return (
            base
            + f"MYSHOPZZY SALES & KB RULE: Answer strictly using Retrieved Context & Conversation History. {explain_hint}"
            "Annual plans (use spoken words, never digits, never claim features belong to the Pro plan, and offer team confirmation if asked which plan has which feature): "
            "Pro = one thousand nine hundred ninety-nine rupees per year, "
            "Advance = two thousand nine hundred ninety-nine rupees per year, "
            "International = nine thousand five hundred ninety-nine rupees per year. "
            "Objection guidance: if price feels high, note Pro costs less than six rupees a day and suggest seeing a demo; Instagram sufficient -> keep Instagram and save DM time with direct orders; need time -> demo takes ten minutes; sales guarantee -> depends on products and marketing, all selling tools provided."
            f"{discovery_line}"
        )

    if route == "mixed":
        return (
            base
            + "HYBRID RESPONSE RULE: Combine Retrieved Context (with concrete numbers/examples in Explain Mode) and brief conversational guidance matching the active mode length budget."
            f"{discovery_line}"
        )

    # general_knowledge / follow_up_general
    call_flow_override = (
        discovery_line
        if ("CALL FLOW STEP" in discovery_line or "ACTIVE CUSTOMER PROFILE" in discovery_line or "GOAL:" in discovery_line)
        else ""
    )
    return (
        base
        + "GENERAL KNOWLEDGE MODE: Answer naturally and concisely in 1-2 short spoken sentences matching the caller's language."
        + call_flow_override
    )


async def _prepare_turn_context(
    db: Session,
    *,
    query: str,
    history: Optional[List[Dict[str, str]]] = None,
    customer_id: Optional[uuid.UUID] = None,
    customer_name: Optional[str] = None,
    customer_record: Optional[Any] = None,
    honorific_override: Optional[str] = None,
    language_override: Optional[str] = None,
    detected_code: Optional[str] = None,
    fallback_language: str = "English",
    app_settings: Optional[Any] = None,
    channel: str = "web",
    identity_verified: Optional[bool] = None,
    call_memory: Optional[Dict[str, Any]] = None,
    skip_llm_profile_extract: bool = False,
) -> Dict[str, Any]:
    """Classify intent, route RAG vs general knowledge, enforce privacy, and build call-agent prompt."""
    clean_query = (query or "").strip()
    if not clean_query:
        raise VoiceOrchestratorError(
            code="EMPTY_QUERY",
            message="No speech or text was detected. Please speak clearly or type a question.",
        )

    app_settings = app_settings or SettingsService(db).get_cached_default()
    compact_hist = compact_history_turns(history or [], recent_turns=6)
    requested_lang = language_override or app_settings.language
    call_state = get_or_init_call_state(call_memory, customer_name=customer_name)
    effective_fallback = call_state.get("call_language") or fallback_language
    lang_analysis = analyze_multilingual_turn(
        clean_query,
        requested_lang,
        detected_code=detected_code,
        fallback_language=effective_fallback,
    )
    effective_language = lang_analysis["response_language"]
    if (
        call_state.get("call_language") in SUPPORTED_LANGUAGES
        and not lang_analysis.get("code_mix_style", "").startswith("switched_")
    ):
        anchored = str(call_state["call_language"])
        if anchored == "Telugu" and effective_language == "English":
            low_q = clean_query.lower()
            is_booking_or_social = (
                call_state.get("demo_status") in {"accepted", "booked"}
                or bool(_SHORT_ACK_ONLY_RE.match(clean_query))
                or any(k in low_q for k in ("thank", "pro plan", "advance plan", "demo", "arrange"))
            )
            if is_booking_or_social:
                effective_language = "Telugu"
    call_state["call_language"] = effective_language
    if call_memory is not None:
        call_memory["booking_language"] = call_state["call_language"]
    lang_meta = SUPPORTED_LANGUAGES[effective_language]
    verified = bool(identity_verified) if identity_verified is not None else (customer_id is not None)

    doc_terms = _collect_doc_terms(db)
    intent = classify_conversation_intent(clean_query, compact_hist, doc_terms=doc_terms)
    route = intent["route"]
    rag_used = bool(intent["use_rag"])
    general_used = bool(intent["use_general_knowledge"])
    escalation_requested = bool(intent["escalation_requested"])

    total_chunks = 0
    matches: List[Dict[str, Any]] = []
    customer_matches: List[Dict[str, Any]] = []
    retrieval_mode = "skipped_non_rag"
    rag_ms = 0.0

    discovery = _analyze_sales_discovery_state(
        history or [],
        clean_query,
        customer_name=customer_name,
        customer=customer_record,
        honorific_override=honorific_override,
    )
    is_short_ack = bool(discovery.get("is_short_ack")) and not discovery.get("opening_step_hint") and route not in {
        "polite_decline",
        "polite_busy",
        "ai_identity",
        "human_transfer",
    }
    response_mode = (
        classify_response_mode(clean_query, route, is_short_ack=is_short_ack)
        if channel in {"telephone", "web"}
        else "explain"
    )
    if discovery.get("opening_step_hint", "").startswith("CALL FLOW STEP B") or discovery.get("opening_step_hint", "").startswith("CALL FLOW STEP C"):
        response_mode = "short"

    is_broad_overview = bool(_BROAD_OVERVIEW_RE.search(clean_query))
    next_explain_part: Optional[Tuple[str, str]] = None
    if response_mode == "explain" and is_broad_overview:
        covered = set((call_memory or {}).get("explain_parts_covered") or [])
        for pk, pdesc in _EXPLAIN_PARTS_ORDER:
            if pk not in covered:
                next_explain_part = (pk, pdesc)
                break
        if next_explain_part is None:
            next_explain_part = _EXPLAIN_PARTS_ORDER[0]
        if next_explain_part[0] == "website":
            intent["search_query"] = "no code website design themes banners 10 images product management bulk excel upload categories"
        elif next_explain_part[0] == "orders_delivery":
            intent["search_query"] = "order management shipping integrations shiprocket shipmozo abandoned orders coupons"
        elif next_explain_part[0] == "pos_billing":
            intent["search_query"] = "pos point of sale cash card upi gst offline billing accounts employee permissions"
        elif next_explain_part[0] == "plans":
            intent["search_query"] = "annual subscription plans overview pro 1999 advance 2999 international 9599 trial"
    if call_memory is not None and not call_memory.get("customer_first_name"):
        clean_fn = _extract_clean_customer_name(customer_name or (getattr(customer_record, "name", None) if customer_record is not None else None))
        if clean_fn:
            call_memory["customer_first_name"] = clean_fn.split()[0]

    allow_closing_question = route in {"polite_decline", "polite_busy"}
    call_stage = int(call_memory.get("stage", 6)) if call_memory is not None else 6
    stage_label = f"STAGE_{call_stage}_FREE_CONVERSATION" if call_stage >= 6 else f"STAGE_{call_stage}"
    stage_crm_patch: Optional[Dict[str, Any]] = None
    stage_call_ended = False
    early_return_question: Optional[str] = None
    cached_faq_reply: Optional[str] = None
    goal_directive: Optional[str] = None

    profile_obj: Optional[Dict[str, Any]] = (
        get_or_init_customer_profile(call_memory, customer_name=customer_name)
        if call_memory is not None
        else None
    )
    if profile_obj is not None:
        awaiting_site = str((call_memory or {}).get("last_goal_label") or "") == "GOAL_DISCOVER_WEBSITE"
        _merge_customer_profile(
            profile_obj,
            _quick_extract_profile_updates(clean_query, profile_obj, awaiting_website=awaiting_site),
        )

    if (
        channel in {"telephone", "web"}
        and call_memory is not None
        and int(call_memory.get("stage", 6)) >= 2
        and (
            _is_buying_signal(clean_query, call_state=call_state)
            or call_state.get("demo_status") in {"accepted", "booked", "offered"}
            or str(call_memory.get("demo_state") or "idle") != "idle"
        )
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
    ):
        early_demo_res = advance_demo_booking_machine(
            query=clean_query,
            call_memory=call_memory,
            language=effective_language,
            honorific=discovery["honorific"],
            route=route,
            customer_name=customer_name,
            customer_phone=getattr(customer_record, "phone", None) if customer_record is not None else call_memory.get("customer_phone"),
        )
        if early_demo_res is not None:
            call_stage = int(early_demo_res.get("stage", 7))
            stage_label = str(early_demo_res.get("stage_label") or "DEMO_BOOKING")
            if early_demo_res.get("crm_patch"):
                stage_crm_patch = {**(stage_crm_patch or {}), **early_demo_res["crm_patch"]}
            stage_call_ended = bool(early_demo_res.get("call_ended"))
            if early_demo_res.get("mode") == "scripted":
                cached_faq_reply = early_demo_res["reply"]
                response_mode = "short"
                rag_used = False
                general_used = False
                allow_closing_question = stage_call_ended
            elif early_demo_res.get("mode") == "early_question":
                early_return_question = early_demo_res.get("return_question")
                if response_mode != "explain" and not (_EXPLAIN_MODE_RE.search(clean_query) or route in {"company_specific", "follow_up_company", "mixed"}):
                    response_mode = "short"
                is_short_ack = False
                allow_closing_question = False

    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and route not in {"polite_decline", "polite_busy"}
        and not _is_buying_signal(clean_query, call_state=call_state)
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
    ):
        sec4_hit = _match_section4_rule_reply(
            clean_query,
            profile=profile_obj,
            language=effective_language,
            honorific=discovery["honorific"],
        )
        if sec4_hit:
            stage_label, cached_faq_reply = sec4_hit
            response_mode = "short"
            rag_used = False
            general_used = False
            if stage_label == "OBJECTION_PRICE" and call_state.get("demo_status") == "not_offered":
                call_memory["demo_offered"] = True
                call_memory["demo_state"] = "offered"
                call_state["demo_status"] = "offered"

    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and (int(call_memory.get("stage", 6)) >= 2 or _KB_INQUIRY_CUE_RE.search(clean_query))
        and route not in {"polite_decline", "polite_busy"}
        and not _is_buying_signal(clean_query, call_state=call_state)
        and call_state.get("purchase_intent") != "ready_to_buy"
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
    ):
        price_faq = _match_cached_voice_faq(
            query=clean_query,
            language=effective_language,
            honorific=discovery["honorific"],
            kb_ready=bool(doc_terms),
            profile=profile_obj,
        )
        if price_faq:
            plan_hit = _extract_plan_interest(clean_query, call_state.get("plan_interest"))
            if plan_hit:
                call_state["plan_interest"] = plan_hit
            if call_state.get("purchase_intent") == "none" and any(k in clean_query.lower() for k in ("price", "plan", "cost", "ఎంత", "ధర")):
                call_state["purchase_intent"] = "interested"
            cached_faq_reply = price_faq
            response_mode = "explain" if len(price_faq.split(".")) >= 2 else "short"
            rag_used = False
            general_used = False
            discovery_done = bool(
                (profile_obj or {}).get("business_type")
                and str((profile_obj or {}).get("has_website") or "").lower() in {"yes", "no"}
                and (profile_obj or {}).get("sales_channels")
                and ((profile_obj or {}).get("main_problem") or (profile_obj or {}).get("orders_per_day") or (profile_obj or {}).get("product_count"))
            )
            if discovery_done and not early_return_question:
                call_stage = max(call_stage, 6)
                call_memory["stage"] = call_stage
            if not early_return_question:
                stage_label = "STAGE_6_FEATURES_ANSWER" if "features" in clean_query.lower() or "ఫీచర్" in clean_query.lower() else "STAGE_6_PRICE_ANSWER"

    if (
        not cached_faq_reply
        and early_return_question is None
        and channel in {"telephone", "web"}
        and call_memory is not None
        and int(call_memory.get("stage", 6)) < 6
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
    ):
        stage_res = advance_call_stage_machine(
            query=clean_query,
            call_memory=call_memory,
            language=effective_language,
            honorific=discovery["honorific"],
            route=route,
            customer_name=customer_name,
        )
        if stage_res is not None:
            call_stage = int(stage_res.get("stage", call_stage))
            stage_label = str(stage_res.get("stage_label") or stage_label)
            stage_crm_patch = stage_res.get("crm_patch")
            stage_call_ended = bool(stage_res.get("call_ended"))
            if stage_res.get("mode") == "scripted":
                cached_faq_reply = stage_res["reply"]
                response_mode = "short"
                rag_used = False
                general_used = False
                allow_closing_question = stage_call_ended
            elif stage_res.get("mode") == "early_question":
                early_return_question = stage_res.get("return_question")
                if response_mode != "explain" and not (_EXPLAIN_MODE_RE.search(clean_query) or route in {"company_specific", "follow_up_company", "mixed"}):
                    response_mode = "short"
                is_short_ack = False
                allow_closing_question = False
            elif stage_res.get("mode") == "goal_guided":
                goal_directive = stage_res.get("goal_directive")
                if call_stage in {3, 4, 5, 6}:
                    is_short_ack = False
                    if response_mode != "explain":
                        response_mode = "short"
                if (
                    call_stage == 3
                    and not (profile_obj or {}).get("business_type")
                    and "?" not in clean_query
                    and not _KB_INQUIRY_CUE_RE.search(clean_query)
                    and len(clean_query.split()) <= 8
                    and route not in {"company_specific", "unknown_company_info", "ai_identity", "human_transfer", "polite_decline", "polite_busy"}
                ):
                    hon_s3 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                    if effective_language == "English":
                        cached_faq_reply = "What kind of business do you run?"
                    elif effective_language == "Hindi":
                        cached_faq_reply = "आप कौन सा business करते हैं?"
                    else:
                        cached_faq_reply = f"ఏ business చేస్తున్నారు {hon_s3}?"
                    response_mode = "micro"
                    rag_used = False
                    general_used = False
                elif (
                    call_stage == 5
                    and stage_label == "GOAL_DISCOVER_PROBLEM"
                    and len(clean_query.split()) >= 4
                    and "?" not in clean_query
                    and not _KB_INQUIRY_CUE_RE.search(clean_query)
                    and not call_memory.get("used_mid_story_prompt")
                ):
                    # Natural human rhythm: crisp single-clip follow-up (~1.5s) letting customer explain workflow
                    call_memory["used_mid_story_prompt"] = True
                    hon_s5 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                    if effective_language == "English":
                        cached_faq_reply = f"Got it, {hon_s5}. How many daily orders?"
                    elif effective_language == "Hindi":
                        cached_faq_reply = "अच्छा, रोज़ कितने orders आते हैं?"
                    else:
                        cached_faq_reply = "అలాగా, రోజుకి ఎన్ని orders?"
                    response_mode = "micro"
                    rag_used = False
                    general_used = False
                elif (
                    call_stage == 6
                    and stage_label == "STAGE_6_FREE_CONVERSATION"
                    and "?" not in clean_query
                    and not _KB_INQUIRY_CUE_RE.search(clean_query)
                    and bool((profile_obj or {}).get("main_problem"))
                    and not call_memory.get("used_empathy_micro")
                    and not _DEMO_EXPLICIT_ASK_RE.search(clean_query)
                ):
                    call_memory["used_empathy_micro"] = True
                    hon_s6 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                    if effective_language == "English":
                        cached_faq_reply = f"I understand, {hon_s6}. With your own website, all orders come into one dashboard."
                    elif effective_language == "Hindi":
                        cached_faq_reply = f"मैं समझता हूं {hon_s6}, website से सारे orders एक dashboard में आ जाते हैं।"
                    else:
                        cached_faq_reply = f"అవును {hon_s6}, కష్టమే. Website ఉంటే customers direct గా order చేస్తారు, అన్నీ ఒకే dashboard లో వస్తాయి."
                    call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
                    response_mode = "short"
                    rag_used = False
                    general_used = False
                if call_stage == 6 and _DEMO_EXPLICIT_ASK_RE.search(clean_query):
                    demo_res = advance_demo_booking_machine(
                        query=clean_query,
                        call_memory=call_memory,
                        language=effective_language,
                        honorific=discovery["honorific"],
                        route=route,
                        customer_name=customer_name,
                        customer_phone=getattr(customer_record, "phone", None) if customer_record is not None else call_memory.get("customer_phone"),
                    )
                    if demo_res is not None:
                        if call_memory.get("booking_language") in SUPPORTED_LANGUAGES:
                            effective_language = str(call_memory["booking_language"])
                            lang_meta = SUPPORTED_LANGUAGES[effective_language]
                        call_stage = int(demo_res.get("stage", 7))
                        stage_label = str(demo_res.get("stage_label") or "DEMO_BOOKING")
                        if demo_res.get("crm_patch"):
                            stage_crm_patch = {**(stage_crm_patch or {}), **demo_res["crm_patch"]}
                        stage_call_ended = bool(demo_res.get("call_ended"))
                        if demo_res.get("mode") == "scripted":
                            cached_faq_reply = demo_res["reply"]
                            response_mode = "short"
                            rag_used = False
                            general_used = False
                            allow_closing_question = stage_call_ended
                        elif demo_res.get("mode") == "early_question":
                            early_return_question = demo_res.get("return_question")
                            response_mode = "short"
                            is_short_ack = True
                            allow_closing_question = False
    elif (
        not cached_faq_reply
        and early_return_question is None
        and channel in {"telephone", "web"}
        and call_memory is not None
        and int(call_memory.get("stage", 6)) >= 6
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
    ):
        demo_res = advance_demo_booking_machine(
            query=clean_query,
            call_memory=call_memory,
            language=effective_language,
            honorific=discovery["honorific"],
            route=route,
            customer_name=customer_name,
            customer_phone=getattr(customer_record, "phone", None) if customer_record is not None else call_memory.get("customer_phone"),
        )
        if demo_res is not None:
            if call_memory.get("booking_language") in SUPPORTED_LANGUAGES:
                effective_language = str(call_memory["booking_language"])
                lang_meta = SUPPORTED_LANGUAGES[effective_language]
            call_stage = int(demo_res.get("stage", 7))
            stage_label = str(demo_res.get("stage_label") or "DEMO_BOOKING")
            if demo_res.get("crm_patch"):
                stage_crm_patch = demo_res["crm_patch"]
            stage_call_ended = bool(demo_res.get("call_ended"))
            if demo_res.get("mode") == "scripted":
                cached_faq_reply = demo_res["reply"]
                response_mode = "short"
                rag_used = False
                general_used = False
                allow_closing_question = stage_call_ended
            elif demo_res.get("mode") == "early_question":
                early_return_question = demo_res.get("return_question")
                if response_mode != "explain" and not (_EXPLAIN_MODE_RE.search(clean_query) or route in {"company_specific", "follow_up_company", "mixed"}):
                    response_mode = "short"
                is_short_ack = False
                allow_closing_question = False
        elif not is_short_ack and route in {"company_specific", "follow_up_company", "mixed", "discovery_reply"}:
            call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
            if route == "discovery_reply" and response_mode == "short" and not _KB_INQUIRY_CUE_RE.search(clean_query):
                response_mode = "micro"
            if (
                not cached_faq_reply
                and response_mode == "micro"
                and "?" not in clean_query
                and not _KB_INQUIRY_CUE_RE.search(clean_query)
                and bool((profile_obj or {}).get("main_problem"))
                and not call_memory.get("used_empathy_micro")
            ):
                call_memory["used_empathy_micro"] = True
                hon_s6 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                if effective_language == "English":
                    cached_faq_reply = f"I understand, {hon_s6}. With your own website, all orders come into one dashboard."
                elif effective_language == "Hindi":
                    cached_faq_reply = f"मैं समझता हूं {hon_s6}, website से सारे orders एक dashboard में आ जाते हैं।"
                else:
                    cached_faq_reply = f"అవును {hon_s6}, కష్టమే. Website ఉంటే customers direct గా order చేస్తారు, అన్నీ ఒకే dashboard లో వస్తాయి."
                call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
                rag_used = False
                general_used = False

    if (
        not cached_faq_reply
        and call_memory is None
        and channel in {"telephone", "web"}
        and stream_gemini_chat is _ORIG_STREAM_GEMINI
        and response_mode == "short"
    ):
        if (
            discovery.get("opening_step_hint", "").startswith("CALL FLOW STEP B")
            and bool(discovery.get("is_short_ack"))
            and route not in {"polite_decline", "polite_busy", "ai_identity", "human_transfer"}
        ):
            hon_b = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
            if effective_language == "English":
                en_b = f", {hon_b}" if hon_b in {"sir", "madam"} else ""
                cached_faq_reply = f"Can we talk for two minutes{en_b}?"
            elif effective_language == "Hindi":
                hi_b = hon_b if hon_b in {"sir", "madam"} else "जी"
                cached_faq_reply = f"क्या हम दो मिनट बात कर सकते हैं {hi_b}?"
            else:
                cached_faq_reply = f"ఒక two minutes మాట్లాడొచ్చా {hon_b}?"
        elif (
            discovery.get("opening_step_hint", "").startswith("CALL FLOW STEP C")
            and route not in {"polite_decline", "polite_busy", "ai_identity", "human_transfer"}
        ):
            hon_c = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
            if effective_language == "English":
                en_c = f", {hon_c}" if hon_c in {"sir", "madam"} else ""
                cached_faq_reply = f"Great{en_c}! What kind of business do you run?"
            elif effective_language == "Hindi":
                hi_c = hon_c if hon_c in {"sir", "madam"} else "जी"
                cached_faq_reply = f"बढ़िया {hi_c}, आप कौन सा business करते हैं?"
            else:
                cached_faq_reply = f"Super {hon_c}! మీరు ఏ business చేస్తున్నారు?"

    extract_llm_task: Optional[asyncio.Task] = None
    needs_profile_fill = profile_obj is not None and (
        not profile_obj.get("business_type")
        or profile_obj.get("has_website") in {None, "unknown"}
        or not profile_obj.get("sales_channels")
        or not profile_obj.get("main_problem")
    )
    if (
        not skip_llm_profile_extract
        and profile_obj is not None
        and not cached_faq_reply
        and needs_profile_fill
        and len(clean_query.split()) >= 5
        and int((call_memory or {}).get("stage", 6)) >= 3
        and route not in {"greeting", "company_specific", "unknown_company_info", "escalation", "transfer", "polite_decline", "polite_busy"}
        and channel in {"telephone", "web"}
        and stream_gemini_chat is _ORIG_STREAM_GEMINI
        and bool((settings.GEMINI_API_KEY or "").strip())
        and os.getenv("PYTEST_CURRENT_TEST") is None
    ):
        extract_llm_task = asyncio.create_task(
            extract_customer_profile_llm(
                query=clean_query,
                profile=profile_obj,
                history=compact_hist,
                model_override=(
                    settings.GEMINI_MODEL
                    if (
                        settings.GEMINI_MODEL
                        and (not getattr(app_settings, "ai_model", None) or getattr(app_settings, "ai_model", None) == "gemini-2.5-flash")
                    )
                    else getattr(app_settings, "ai_model", None)
                ),
            )
        )

    if rag_used and not cached_faq_reply:
        query_lower = clean_query.lower()
        requested_metrics = [m for m in _SENSITIVE_UNLISTED_METRICS if m in query_lower]
        ks = KnowledgeService(db)
        if (
            route in {"company_specific", "follow_up_company"}
            and requested_metrics
            and not verified
            and not ks.corpus_contains_any(requested_metrics, customer_id=customer_id)
        ):
            route = "unknown_company_info"
            retrieval_mode = "ram_metric_absent"
        else:
            top_k = 3 if channel in {"telephone", "web"} else max(1, min(20, app_settings.rag_top_k))
            fast_thresh = 2.6 if channel in {"telephone", "web"} else None
            t_rag = time.perf_counter()
            total_chunks, matches, retrieval_mode = await ks.search_knowledge_hybrid(
                intent["search_query"],
                top_k=top_k,
                customer_id=customer_id,
                fast_lexical_threshold=fast_thresh,
            )
            if verified and customer_id is not None:
                customer_matches = lookup_matching_customers(db, clean_query, customer_id=customer_id)
            rag_ms = round((time.perf_counter() - t_rag) * 1000.0, 1)

            # Detect unknown company metrics/questions when retrieved chunks do not contain the requested metric
            if route in {"company_specific", "follow_up_company"}:
                combined_ctx_lower = " ".join(
                    (m.get("content") or "").lower() for m in matches
                )
                missing_metric = bool(
                    requested_metrics
                    and not any(m in combined_ctx_lower for m in requested_metrics)
                )
                if (len(matches) == 0 and len(customer_matches) == 0) or missing_metric:
                    route = "unknown_company_info"

    selected_matches = matches[:3] if (channel in {"telephone", "web"} and len(matches) > 3) else matches
    used_chunks_meta = [
        {
            "chunk_index": m.get("chunk_index"),
            "topic": ((m.get("content") or "").splitlines()[0] if (m.get("content") or "").strip() else ""),
            "score": m.get("score"),
        }
        for m in selected_matches
    ]
    context_blocks = [
        (
            _format_voice_context_block(m, explain_mode=(response_mode == "explain"))
            if channel in {"telephone", "web"}
            else (
                f"[Source: {m['document_name']}"
                f"{' · p.' + str(m['page_number']) if m.get('page_number') else ''}"
                f" · Chunk #{m['chunk_index']}]\n{m['content']}"
            )
        )
        for m in selected_matches
    ]
    if verified:
        for cust in customer_matches:
            summary_note = f" | Summary: {cust['previous_summary']}" if cust["previous_summary"] else ""
            context_blocks.append(
                f"[Verified Customer Record: {cust['name']} | Type: {cust['customer_type']} | "
                f"Category: {cust['enquiry_category']}{summary_note}]"
            )

    if context_blocks:
        context_text = "\n\n".join(context_blocks)
    elif rag_used:
        context_text = (
            "[No matching verified MyShopzzy details found in the active knowledge base for this exact question. Offer a sales-team confirmation or callback instead of guessing.]"
        )
    else:
        context_text = ""

    if extract_llm_task is not None:
        def _apply_bg_profile(t: asyncio.Task) -> None:
            try:
                if t.cancelled() or t.exception() is not None:
                    return
                llm_prof_updates = t.result()
                if llm_prof_updates and profile_obj is not None:
                    _merge_customer_profile(profile_obj, llm_prof_updates)
                    if profile_obj.get("business_type") and call_memory is not None:
                        call_memory["business_type"] = profile_obj["business_type"]
            except Exception:
                pass

        if extract_llm_task.done():
            _apply_bg_profile(extract_llm_task)
            if call_stage < 6 and goal_directive is not None and profile_obj is not None:
                call_stage, stage_label, goal_directive = _resolve_next_sales_goal(
                    profile_obj, call_memory, clean_query, discovery["honorific"]
                )
                call_memory["stage"] = call_stage
        else:
            # Never block first-audio reaction/LLM first token waiting on secondary JSON extraction
            extract_llm_task.add_done_callback(_apply_bg_profile)

    # discovery & cached_faq_reply already resolved above before optional RAG lookup
    discovery_guidance = ""
    if profile_obj is not None and (goal_directive or call_stage >= 3):
        profile_json = json.dumps(profile_obj, ensure_ascii=False)
        goal_part = f"\nNEXT GOAL: {goal_directive}" if goal_directive else ""
        discovery_guidance = (
            f"Here is the customer profile and the last 6 turns. "
            f"Answer any question in the customer's last message first. "
            f"Never ask about anything already known in the profile. Ask at most one question, for the next missing step.\n"
            f"CUSTOMER PROFILE:\n{profile_json}{goal_part}\n"
            "Respond to what the customer just said first using their exact details."
        )
    elif discovery.get("opening_step_hint"):
        discovery_guidance = discovery["opening_step_hint"]
    elif is_short_ack:
        missing = discovery["missing_labels"]
        next_q = missing[0] if missing else "how they currently handle orders or billing"
        discovery_guidance = (
            f"CALL FLOW SHORT ACKNOWLEDGEMENT (MANDATORY): Caller said only '{clean_query}'. "
            f"Reply in EXACTLY ONE short sentence (~10-14 words) asking ONLY about {next_q}. NEVER start a long pitch."
        )
    elif route in {"company_specific", "follow_up_company", "discovery_reply", "mixed", "greeting", "clarification"}:
        already_str = (
            f"Already known ({', '.join(discovery['known_summary'])}) — NEVER re-ask these. "
            if discovery["known_summary"]
            else ""
        )
        missing = discovery["missing_labels"]
        if missing:
            discovery_guidance = (
                f"CONSULTATIVE DISCOVERY STEP: {already_str}"
                f"Next single question to weave in naturally: ask about {missing[0]}. "
                f"Recommended plan guide (only explain once needs are clear or asked): {discovery['plan_hint']}."
            )
        else:
            if call_state.get("demo_status") in {"accepted", "booked", "declined"}:
                discovery_guidance = (
                    f"CONSULTATIVE FOLLOW-UP STEP: {already_str}"
                    f"Answer clearly in {effective_language}. Demo status is '{call_state.get('demo_status')}'—STRICTLY NEVER offer or ask for a demo again."
                )
            else:
                discovery_guidance = (
                    f"CONSULTATIVE CONVERSION STEP: {already_str}"
                    f"Explain value for {discovery['plan_hint']} matched to their needs, and politely ask permission for a quick free demo tomorrow."
                )

    # Remove legacy post-RAG vague FAQ bypass so Explain Mode uses real top-3 KB chunks.
    system_prompt = _build_call_agent_system_prompt(
        route=route,
        lang_instruction=lang_meta["instruction"],
        language=effective_language,
        channel=channel,
        app_settings=app_settings,
        identity_verified=verified,
        code_mix_instruction=lang_analysis.get("code_mix_instruction", ""),
        discovery_guidance=discovery_guidance,
        customer_name=discovery.get("customer_name") or customer_name,
        recent_reactions=discovery.get("recent_reactions"),
        honorific=discovery["honorific"],
        response_mode=response_mode,
        is_short_ack=is_short_ack,
        call_memory=call_memory,
        next_explain_part=next_explain_part,
    )

    escalation_status = (
        "offered"
        if (escalation_requested and getattr(app_settings, "human_transfer_enabled", True))
        else "none"
    )
    logger.info(
        "INTENT_ROUTED channel=%s route=%s mode=%s rag_used=%s general_used=%s chunks_matched=%s escalation=%s rag_ms=%s",
        channel,
        route,
        response_mode,
        rag_used,
        general_used,
        len(matches),
        escalation_status,
        rag_ms,
    )

    call_state = sync_call_state(call_memory, customer_profile=profile_obj, customer_name=customer_name)
    return {
        "clean_query": clean_query,
        "app_settings": app_settings,
        "compact_history": compact_hist,
        "language": effective_language,
        "bcp47": lang_meta["bcp47"],
        "total_chunks": total_chunks,
        "matches": matches,
        "used_chunks": used_chunks_meta,
        "customer_matches": customer_matches,
        "retrieval_mode": retrieval_mode,
        "context_text": context_text,
        "system_prompt": system_prompt,
        "rag_ms": rag_ms,
        "llm_info": get_llm_status(),
        "intent_route": route,
        "rag_used": rag_used,
        "general_knowledge_used": general_used,
        "escalation_status": escalation_status,
        "honorific": discovery["honorific"],
        "is_short_ack": is_short_ack,
        "response_mode": response_mode,
        "explain_part_key": next_explain_part[0] if next_explain_part else None,
        "allow_closing_question": allow_closing_question,
        "cached_faq_reply": cached_faq_reply,
        "call_stage": call_stage,
        "stage_label": stage_label,
        "customer_profile": dict(profile_obj) if profile_obj is not None else None,
        "call_state": dict(call_state),
        "crm_patch": stage_crm_patch,
        "call_ended": stage_call_ended,
        "early_return_question": early_return_question,
    }


def _build_grounded_fallback(
    *,
    matches: List[Dict[str, Any]],
    total_chunks: int,
    language: str = "English",
    honorific: str = "sir",
    call_state: Optional[Dict[str, Any]] = None,
) -> str:
    active_lang = (call_state or {}).get("call_language") or language or "English"
    demo_status = str((call_state or {}).get("demo_status") or "not_offered")
    logger.warning(
        "VOICE_FALLBACK_USED reason=llm_unavailable_grounded lang=%s matches=%s demo_status=%s",
        active_lang,
        len(matches),
        demo_status,
    )
    if matches:
        top = matches[0]
        content = str(top.get("content") or "")
        return _sanitize_voice_text_rules(f"Based on {top['document_name']}: {content}", honorific=honorific, language=active_lang)
    if active_lang == "Telugu":
        if demo_status in {"accepted", "booked"}:
            dt = (call_state or {}).get("demo_datetime") or ""
            return f"సరే {honorific}, మీ call {dt} కి confirm అయ్యింది. మా team మిమ్మల్ని సంప్రదిస్తారు."
        return f"ఆ విషయం నేను guess చేసి చెప్పను {honorific}. Note చేసుకుని మా team నుంచి confirm చేయిస్తాను."
    if total_chunks == 0:
        return (
            "No documents are indexed in the Knowledge Base and GEMINI_API_KEY is not configured. "
            "Upload PDF or DOCX documents and configure GEMINI_API_KEY in backend/.env."
        )
    return "That information is not available in the uploaded documents."


async def generate_assistant_response(
    db: Session,
    *,
    query: str,
    history: List[Dict[str, str]],
    customer_id: Optional[uuid.UUID] = None,
    customer_name: Optional[str] = None,
    customer_record: Optional[Any] = None,
    honorific_override: Optional[str] = None,
    language_override: Optional[str] = None,
    detected_code: Optional[str] = None,
    fallback_language: str = "English",
    channel: str = "web",
    identity_verified: Optional[bool] = None,
    max_tokens_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Classify intent, retrieve Qdrant + PostgreSQL context when needed, and generate Gemini 2.5 Flash reply."""
    ctx = await _prepare_turn_context(
        db,
        query=query,
        history=history,
        customer_id=customer_id,
        customer_name=customer_name,
        customer_record=customer_record,
        honorific_override=honorific_override,
        language_override=language_override,
        detected_code=detected_code,
        fallback_language=fallback_language,
        channel=channel,
        identity_verified=identity_verified,
    )
    app_settings = ctx["app_settings"]
    llm_info = ctx["llm_info"]
    t_llm = time.perf_counter()

    if llm_info["provider"] == "gemini":
        model_name = settings.GEMINI_MODEL or "gemini-2.5-flash"
        token_cap = min(max_tokens_override, app_settings.max_tokens) if max_tokens_override else app_settings.max_tokens
        voice_timeout = min(float(settings.GEMINI_TIMEOUT_SECONDS), 12.0) if channel in {"telephone", "web"} else None
        try:
            answer = await generate_gemini_chat(
                system_prompt=ctx["system_prompt"],
                context_text=ctx["context_text"],
                history=ctx["compact_history"],
                query=ctx["clean_query"],
                temperature=app_settings.temperature,
                max_tokens=token_cap,
                model_override=model_name,
                timeout_seconds=voice_timeout,
            )
        except GeminiServiceError as exc:
            raise VoiceOrchestratorError(
                code=exc.code,
                message=exc.message,
                status_code=getattr(exc, "status_code", None),
                request_id=getattr(exc, "request_id", None),
                model=getattr(exc, "model", None) or model_name,
                failure_reason=getattr(exc, "failure_reason", None),
                latency_ms=getattr(exc, "latency_ms", None) or round((time.perf_counter() - t_llm) * 1000.0, 1),
                fallback_text=build_gemini_unavailable_fallback(
                    language=ctx["language"],
                    honorific=ctx.get("honorific", "sir"),
                    code=exc.code,
                    call_state=ctx.get("call_state"),
                ),
                language=ctx["language"],
            ) from exc

        if channel in {"telephone", "web"}:
            mode_gen = ctx.get("response_mode", "short")
            gen_max_sents = 1 if ctx.get("is_short_ack") else (4 if mode_gen == "explain" else 2)
            gen_cap = 12 if ctx.get("is_short_ack") else (42 if mode_gen == "explain" else 20)
            answer = _enforce_voice_turn_length(
                answer,
                language=ctx["language"],
                honorific=ctx.get("honorific", "sir"),
                max_sentences=gen_max_sents,
                word_cap=gen_cap,
                allow_closing=bool(ctx.get("allow_closing_question")),
            )
        reply_words = len((answer or "").split())
        logger.info(
            "VOICE_REPLY_GENERATED channel=%s lang=%s route=%s words=%s",
            channel,
            ctx["language"],
            ctx["intent_route"],
            reply_words,
        )

        return {
            "text": answer,
            "reply_words": reply_words,
            "mode": "gemini",
            "model": model_name,
            "sources": ctx["matches"],
            "grounded": len(ctx["matches"]) > 0 or len(ctx["customer_matches"]) > 0,
            "retrieval_mode": ctx["retrieval_mode"],
            "total_chunks_searched": ctx["total_chunks"],
            "language": ctx["language"],
            "bcp47": ctx["bcp47"],
            "rag_ms": ctx["rag_ms"],
            "llm_ms": round((time.perf_counter() - t_llm) * 1000.0, 1),
            "intent_route": ctx["intent_route"],
            "rag_used": ctx["rag_used"],
            "general_knowledge_used": ctx["general_knowledge_used"],
            "escalation_status": ctx["escalation_status"],
            "call_stage": ctx.get("call_stage", 6),
            "stage_label": ctx.get("stage_label", "STAGE_6_FREE_CONVERSATION"),
            "customer_profile": ctx.get("customer_profile"),
            "call_state": ctx.get("call_state"),
            "crm_patch": ctx.get("crm_patch"),
            "call_ended": bool(ctx.get("call_ended")),
        }

    reply = _build_grounded_fallback(
        matches=ctx["matches"],
        total_chunks=ctx["total_chunks"],
        language=ctx["language"],
        honorific=ctx.get("honorific", "sir"),
        call_state=ctx.get("call_state"),
    )
    return {
        "text": reply,
        "mode": "rag_grounded_local",
        "model": ctx["retrieval_mode"],
        "sources": ctx["matches"],
        "grounded": len(ctx["matches"]) > 0 or len(ctx["customer_matches"]) > 0,
        "retrieval_mode": ctx["retrieval_mode"],
        "total_chunks_searched": ctx["total_chunks"],
        "language": ctx["language"],
        "bcp47": ctx["bcp47"],
        "rag_ms": ctx["rag_ms"],
        "llm_ms": round((time.perf_counter() - t_llm) * 1000.0, 1),
        "intent_route": ctx["intent_route"],
        "rag_used": ctx["rag_used"],
        "general_knowledge_used": ctx["general_knowledge_used"],
        "escalation_status": ctx["escalation_status"],
        "customer_profile": ctx.get("customer_profile"),
    }


async def stream_assistant_response(
    db: Session,
    *,
    query: str,
    history: List[Dict[str, str]],
    customer_id: Optional[uuid.UUID] = None,
    customer_name: Optional[str] = None,
    customer_record: Optional[Any] = None,
    honorific_override: Optional[str] = None,
    language_override: Optional[str] = None,
    detected_code: Optional[str] = None,
    fallback_language: str = "English",
    app_settings: Optional[Any] = None,
    channel: str = "web",
    identity_verified: Optional[bool] = None,
    max_tokens_override: Optional[int] = None,
    call_memory: Optional[Dict[str, Any]] = None,
    skip_llm_profile_extract: bool = False,
) -> AsyncIterator[Dict[str, Any]]:
    """Yield intent & RAG metadata, streamed Gemini 2.5 Flash tokens, and final completion payload."""
    ctx = await _prepare_turn_context(
        db,
        query=query,
        history=history,
        customer_id=customer_id,
        customer_name=customer_name,
        customer_record=customer_record,
        honorific_override=honorific_override,
        language_override=language_override,
        detected_code=detected_code,
        fallback_language=fallback_language,
        app_settings=app_settings,
        channel=channel,
        identity_verified=identity_verified,
        call_memory=call_memory,
        skip_llm_profile_extract=skip_llm_profile_extract,
    )
    app_settings = ctx["app_settings"]
    llm_info = ctx["llm_info"]
    model_name = settings.GEMINI_MODEL or "gemini-2.5-flash"
    response_mode = ctx.get("response_mode", "short")

    yield {
        "event": "rag_ready",
        "mode": llm_info["provider"],
        "model": model_name if llm_info["provider"] == "gemini" else ctx["retrieval_mode"],
        "sources": ctx["matches"],
        "used_chunks": ctx.get("used_chunks", []),
        "response_mode": response_mode,
        "grounded": len(ctx["matches"]) > 0 or len(ctx["customer_matches"]) > 0,
        "retrieval_mode": ctx["retrieval_mode"],
        "total_chunks_searched": ctx["total_chunks"],
        "language": ctx["language"],
        "bcp47": ctx["bcp47"],
        "rag_ms": ctx["rag_ms"],
        "intent_route": ctx["intent_route"],
        "rag_used": ctx["rag_used"],
        "general_knowledge_used": ctx["general_knowledge_used"],
        "escalation_status": ctx["escalation_status"],
        "call_stage": ctx.get("call_stage", 6),
        "stage_label": ctx.get("stage_label", "STAGE_6_FREE_CONVERSATION"),
        "customer_profile": ctx.get("customer_profile"),
        "crm_patch": ctx.get("crm_patch"),
        "call_ended": bool(ctx.get("call_ended")),
        "is_cached_faq": bool(ctx.get("cached_faq_reply")),
    }

    if llm_info["provider"] == "gemini":
        t_llm = time.perf_counter()
        first_token_ms: Optional[float] = None
        chunks: List[str] = []
        is_short_ack = bool(ctx.get("is_short_ack"))
        cached_faq = ctx.get("cached_faq_reply")
        if cached_faq and (stream_gemini_chat is _ORIG_STREAM_GEMINI or (call_memory or {}).get("force_stage_machine")) and channel in {"telephone", "web"}:
            has_ret_q = bool(ctx.get("early_return_question"))
            cached_faq = _enforce_voice_turn_length(
                cached_faq,
                language=ctx["language"],
                honorific=ctx.get("honorific", "sir"),
                max_sentences=2 if has_ret_q else 4,
                word_cap=45 if has_ret_q else 65,
                allow_closing=bool(ctx.get("allow_closing_question")),
                max_audio_seconds=None,
            )
            if has_ret_q:
                ret_q_cf = _sanitize_voice_text_rules(
                    str(ctx["early_return_question"]).strip(),
                    honorific=ctx.get("honorific", "sir"),
                    language=ctx["language"],
                )
                if ret_q_cf and ret_q_cf not in cached_faq:
                    cached_faq = f"{cached_faq.strip()} {ret_q_cf}".strip()
                    sents_cf = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", cached_faq) if s.strip()]
                    if len(sents_cf) > 4:
                        cached_faq = f"{' '.join(sents_cf[:3])} {sents_cf[-1]}".strip()
            yield {"event": "delta", "text": cached_faq, "cached_faq": True}
            reply_words = len(cached_faq.split())
            record_call_phrases(cached_faq, call_memory, used_part=ctx.get("explain_part_key"))
            sync_call_state(call_memory)
            logger.info(
                "VOICE_REPLY_STREAMED channel=%s lang=%s route=%s mode=%s words=%s llm_first_token_ms=0.5 llm_ms=0.5 cached_faq=True",
                channel,
                ctx["language"],
                ctx["intent_route"],
                response_mode,
                reply_words,
            )
            yield {
                "event": "complete",
                "text": cached_faq,
                "reply_words": reply_words,
                "mode": "gemini_faq_cache",
                "response_mode": response_mode,
                "used_chunks": ctx.get("used_chunks", []),
                "model": model_name,
                "sources": ctx["matches"],
                "grounded": True,
                "retrieval_mode": "cached_voice_faq",
                "total_chunks_searched": ctx["total_chunks"],
                "language": ctx["language"],
                "bcp47": ctx["bcp47"],
                "rag_ms": ctx["rag_ms"],
                "llm_first_token_ms": 0.5,
                "llm_ms": 0.5,
                "intent_route": ctx["intent_route"],
                "rag_used": ctx["rag_used"],
                "general_knowledge_used": ctx["general_knowledge_used"],
                "escalation_status": ctx["escalation_status"],
                "call_stage": ctx.get("call_stage", 6),
                "stage_label": ctx.get("stage_label", "STAGE_6_FREE_CONVERSATION"),
                "customer_profile": ctx.get("customer_profile"),
                "call_state": dict(sync_call_state(call_memory)) if call_memory is not None else ctx.get("call_state"),
                "crm_patch": ctx.get("crm_patch"),
                "call_ended": bool(ctx.get("call_ended")),
            }
            return

        if channel in {"web", "telephone"}:
            mode_token_cap = (
                130
                if response_mode == "explain"
                else (32 if (response_mode == "micro" or is_short_ack) else 72)
            )
            token_cap = min(max_tokens_override, mode_token_cap) if max_tokens_override else mode_token_cap
        else:
            token_cap = (
                min(max_tokens_override, app_settings.max_tokens)
                if max_tokens_override
                else app_settings.max_tokens
            )
        voice_temp = (
            max(0.42, min(0.58, float(app_settings.temperature)))
            if channel in {"web", "telephone"}
            else app_settings.temperature
        )
        is_micro = response_mode == "micro" or is_short_ack
        max_sents = 1 if is_micro else (4 if response_mode == "explain" else 2)
        llm_sent_budget = max(1, max_sents - 1) if ctx.get("early_return_question") else max_sents
        active_cap = (
            28
            if ctx.get("early_return_question")
            else (10 if is_micro else (50 if response_mode == "explain" else 28))
        )
        max_audio_s = 4.0 if is_micro else (12.5 if response_mode == "short" else 16.0)
        voice_timeout = min(float(settings.GEMINI_TIMEOUT_SECONDS), 14.0) if channel in {"telephone", "web"} else None
        emitted_len = 0
        next_sent_to_emit = 0
        raw_so_far = ""
        try:
            async for delta in stream_gemini_chat(
                system_prompt=ctx["system_prompt"],
                context_text=ctx["context_text"],
                history=ctx["compact_history"],
                query=ctx["clean_query"],
                temperature=voice_temp,
                max_tokens=token_cap,
                model_override=model_name,
                timeout_seconds=voice_timeout,
            ):
                if first_token_ms is None:
                    first_token_ms = round((time.perf_counter() - t_llm) * 1000.0, 1)
                raw_so_far += delta
                if channel not in {"web", "telephone"}:
                    chunks.append(delta)
                    yield {"event": "delta", "text": delta}
                    continue

                complete_sents = list(re.finditer(r"(?<!\d)[.!?।]+(?=\s|$)", raw_so_far))
                stop_streaming_llm = False
                while next_sent_to_emit < len(complete_sents) and next_sent_to_emit < llm_sent_budget:
                    s_end = complete_sents[next_sent_to_emit].end()
                    cand_prefix = raw_so_far[:s_end]
                    s_words = len(cand_prefix.split())
                    if next_sent_to_emit > 0 and (
                        s_words > active_cap + 2
                        or _estimate_speech_seconds(cand_prefix) > max_audio_s
                    ):
                        stop_streaming_llm = True
                        break
                    part = raw_so_far[emitted_len:s_end]
                    if part:
                        if is_micro and emitted_len > 0:
                            already_w = len("".join(chunks).split())
                            rem_w = max(0, (active_cap + 1) - already_w)
                            if rem_w == 0:
                                stop_streaming_llm = True
                                break
                        part_clean = _strip_generic_followups(
                            part,
                            allow_closing=bool(ctx.get("allow_closing_question")),
                        )
                        if part_clean:
                            if part[:1].isspace() and emitted_len > 0 and not part_clean[0].isspace():
                                part_clean = " " + part_clean
                            chunks.append(part_clean)
                            yield {"event": "delta", "text": part_clean}
                        emitted_len = s_end
                    next_sent_to_emit += 1
                if next_sent_to_emit >= llm_sent_budget or stop_streaming_llm:
                    break
                if next_sent_to_emit == 0:
                    cur_words = len(raw_so_far.split())
                    if cur_words <= active_cap + 2 and _estimate_speech_seconds(raw_so_far) <= max_audio_s:
                        new_part = raw_so_far[emitted_len:]
                        if new_part:
                            chunks.append(new_part)
                            emitted_len = len(raw_so_far)
                            yield {"event": "delta", "text": new_part}
                elif len(raw_so_far.split()) > active_cap + 6 or _estimate_speech_seconds(raw_so_far) > max_audio_s + 2.5:
                    break
        except GeminiServiceError as exc:
            raise VoiceOrchestratorError(
                code=exc.code,
                message=exc.message,
                status_code=getattr(exc, "status_code", None),
                request_id=getattr(exc, "request_id", None),
                model=getattr(exc, "model", None) or model_name,
                failure_reason=getattr(exc, "failure_reason", None),
                latency_ms=getattr(exc, "latency_ms", None) or round((time.perf_counter() - t_llm) * 1000.0, 1),
                fallback_text=build_gemini_unavailable_fallback(
                    language=ctx["language"],
                    honorific=ctx.get("honorific", "sir"),
                    code=exc.code,
                    call_state=ctx.get("call_state"),
                ),
                language=ctx["language"],
            ) from exc

        full_text = "".join(chunks).strip()
        if channel in {"telephone", "web"}:
            full_text = _enforce_voice_turn_length(
                full_text,
                language=ctx["language"],
                honorific=ctx.get("honorific", "sir"),
                max_sentences=llm_sent_budget,
                word_cap=active_cap,
                allow_closing=bool(ctx.get("allow_closing_question")),
                max_audio_seconds=max_audio_s,
            )
            full_text = remove_repeated_turn_phrases(
                full_text,
                call_memory,
                filler_played=False,
                allow_closing=bool(ctx.get("allow_closing_question")),
                preserve_suffix=ctx.get("early_return_question"),
            )
            if ctx.get("early_return_question"):
                ret_q = _sanitize_voice_text_rules(
                    str(ctx["early_return_question"]).strip(),
                    honorific=ctx.get("honorific", "sir"),
                    language=ctx["language"],
                )
                if ret_q and ret_q not in full_text:
                    yield {"event": "delta", "text": f" {ret_q}"}
                    full_text = f"{full_text} {ret_q}".strip() if full_text else ret_q
            full_text = _enforce_voice_turn_length(
                full_text,
                language=ctx["language"],
                honorific=ctx.get("honorific", "sir"),
                max_sentences=4,
                word_cap=80 if ctx.get("early_return_question") else 65,
                allow_closing=bool(ctx.get("allow_closing_question")),
                max_audio_seconds=None if ctx.get("early_return_question") else 18.0,
            )
            record_call_phrases(
                full_text,
                call_memory,
                used_part=ctx.get("explain_part_key"),
            )
            sync_call_state(call_memory)
            if (
                call_memory is not None
                and ctx.get("call_stage") == 6
                and not ctx.get("early_return_question")
                and ctx.get("intent_route") in {"company_specific", "follow_up_company", "mixed", "discovery_reply"}
            ):
                call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
        reply_words = len(full_text.split())
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 1)
        logger.info(
            "VOICE_REPLY_STREAMED channel=%s lang=%s route=%s mode=%s words=%s llm_first_token_ms=%s llm_ms=%s",
            channel,
            ctx["language"],
            ctx["intent_route"],
            response_mode,
            reply_words,
            first_token_ms or llm_ms,
            llm_ms,
        )
        yield {
            "event": "complete",
            "text": full_text,
            "reply_words": reply_words,
            "mode": "gemini",
            "response_mode": response_mode,
            "used_chunks": ctx.get("used_chunks", []),
            "allow_closing_question": bool(ctx.get("allow_closing_question")),
            "early_return_question": ctx.get("early_return_question"),
            "model": model_name,
            "sources": ctx["matches"],
            "grounded": len(ctx["matches"]) > 0 or len(ctx["customer_matches"]) > 0,
            "retrieval_mode": ctx["retrieval_mode"],
            "total_chunks_searched": ctx["total_chunks"],
            "language": ctx["language"],
            "bcp47": ctx["bcp47"],
            "rag_ms": ctx["rag_ms"],
            "llm_first_token_ms": first_token_ms or llm_ms,
            "llm_ms": llm_ms,
            "intent_route": ctx["intent_route"],
            "rag_used": ctx["rag_used"],
            "general_knowledge_used": ctx["general_knowledge_used"],
            "escalation_status": ctx["escalation_status"],
            "call_stage": ctx.get("call_stage", 6),
            "stage_label": ctx.get("stage_label", "STAGE_6_FREE_CONVERSATION"),
            "customer_profile": ctx.get("customer_profile"),
            "call_state": dict(sync_call_state(call_memory)) if call_memory is not None else ctx.get("call_state"),
            "crm_patch": ctx.get("crm_patch"),
            "call_ended": bool(ctx.get("call_ended")),
        }
        return

    reply = _build_grounded_fallback(
        matches=ctx["matches"],
        total_chunks=ctx["total_chunks"],
        language=ctx["language"],
        honorific=ctx.get("honorific", "sir"),
        call_state=ctx.get("call_state"),
    )
    yield {"event": "delta", "text": reply}
    yield {
        "event": "complete",
        "text": reply,
        "mode": "rag_grounded_local",
        "model": ctx["retrieval_mode"],
        "sources": ctx["matches"],
        "grounded": len(ctx["matches"]) > 0 or len(ctx["customer_matches"]) > 0,
        "retrieval_mode": ctx["retrieval_mode"],
        "total_chunks_searched": ctx["total_chunks"],
        "language": ctx["language"],
        "bcp47": ctx["bcp47"],
        "rag_ms": ctx["rag_ms"],
        "llm_first_token_ms": 0.0,
        "llm_ms": 0.0,
        "intent_route": ctx["intent_route"],
        "rag_used": ctx["rag_used"],
        "general_knowledge_used": ctx["general_knowledge_used"],
        "escalation_status": ctx["escalation_status"],
        "customer_profile": ctx.get("customer_profile"),
    }


async def generate_conversation_summary(
    messages: List[Dict[str, str]],
    *,
    duration_seconds: int = 0,
    language: str = "English",
) -> str:
    """Summarize a MyShopzzy sales conversation using Gemini 2.5 Flash with concise deterministic fallback."""
    if not messages:
        return f"Sales call ended ({duration_seconds}s) with no recorded turns."

    transcript_text = "\n".join(
        f"{'Customer' if m.get('speaker') == 'customer' else 'MyShopzzy AI'}: {m.get('content', '')}"
        for m in messages[-16:]
    )
    resolved_lang = resolve_effective_language(language, text_sample=transcript_text)
    summary_prompt = (
        f"Summarize this MyShopzzy sales call concisely in 1-2 sentences in {resolved_lang}. "
        "Include the prospect's business type (if mentioned), primary interest or objection, lead warmth (Hot/Warm/Cold), and next action or callback status."
    )

    if (settings.GEMINI_API_KEY or "").strip():
        try:
            summary = await generate_gemini_chat(
                system_prompt=summary_prompt,
                context_text="",
                history=[],
                query=transcript_text,
                temperature=0.2,
                max_tokens=160,
                model_override=settings.GEMINI_MODEL or "gemini-2.5-flash",
            )
            if summary:
                return summary
        except GeminiServiceError:
            pass

    customer_msgs = [m["content"] for m in messages if m.get("speaker") == "customer"]
    first_q = customer_msgs[0][:110] if customer_msgs else "General enquiry"
    return (
        f"Voice session ({duration_seconds}s, {len(messages)} turns). "
        f"Primary topic: {first_q}"
    )
