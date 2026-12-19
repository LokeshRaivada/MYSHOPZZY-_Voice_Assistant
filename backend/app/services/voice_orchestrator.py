"""Voice AI response orchestration combining intent classification, PostgreSQL + Qdrant hybrid RAG, general knowledge, memory, and Gemini 2.5 Flash."""

import asyncio
from datetime import date, datetime, time as dt_time, timedelta, timezone
import json
from pathlib import Path
import logging
import os
import random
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
        "pro_plan": {
            "text": "Pro plan సంవత్సరానికి one thousand nine hundred ninety-nine rupees, unlimited products, shop billing, Shiprocket delivery, coupons ఇంకా payment gateway అన్నీ ఉంటాయి, commission ఉండదు",
            "confirmed": True,
        },
        "advance_plan": {
            "text": "Advance plan సంవత్సరానికి two thousand nine hundred ninety-nine rupees, Pro లో ఉన్నవన్నీ ఉండి extra గా వేరే దేశాల నుంచి orders ఇంకా web push notifications వస్తాయి, commission ఉండదు",
            "confirmed": True,
        },
        "instant_website": {"text": "మా MyShopzzy లో website కొన్ని నిమిషాల్లోనే ready అవుతుంది sir", "confirmed": True},
        "no_commission": {
            "text": "మీ customers website లో కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది sir, మేము commission తీసుకోము.",
            "confirmed": True,
        },
        "gateway_note": {
            "text": "Payment gateway charges మాత్రం gateway బట్టి ఉండొచ్చు, మా team exact గా చెప్తారు.",
            "confirmed": True,
        },
        "free_trial": {
            "text": "Fifteen days free trial ఉంది, card అవసరం లేదు, twenty-five products వరకు పెట్టుకోవచ్చు, trial లో five percent sales commission ఉంటుంది",
            "confirmed": True,
        },
        "international_plan": {
            "text": "International plan (9,599) — unconfirmed; do not mention unless explicitly confirmed",
            "confirmed": False,
        },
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
    if not bool((cl.get("international_plan") or {}).get("confirmed", False)):
        out = re.sub(
            r"[^.!?।]*(?:9,599|9599|nine\s+thousand\s+five\s+hundred\s+(?:and\s+)?ninety[-\s]*nine|international\s+plan)[^.!?।]*[.!?।]?\s*",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    if not bool((cl.get("client_examples") or {}).get("confirmed", False)):
        out = re.sub(
            r"[^.!?।]*(?:20\s*[–-]\s*30\s*businesses|50\+\s*businesses|shops?\s*కి\s*websites?\s*చేశాం|websites?\s*చేశాం)[^.!?।]*[.!?।]?\s*",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    # Never claim unverified features (outside verified Pro/Advance catalog) belong to Pro/Advance plans
    out = re.sub(
        r"[^.!?।]*(?:pro|advance)\s+plan[^.!?।]*(?:employee\s+permissions|shipmozo|\berp\b|\bcrm\b|whatsapp\s+bot|loyalty\s+points|tally|multi[-\s]?branch|ai\s+chatbot)[^.!?।]*[.!?।]?\s*",
        " ",
        out,
        flags=re.IGNORECASE,
    )
    # Never invent non-KB features ("WhatsApp ordering", "digital billing", "WhatsApp bots", etc.)
    out = re.sub(
        r"\bwhatsapp\s+ordering\b",
        "website orders on one screen",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bdigital\s+billing\b",
        "app bill generation",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"వాట్సాప్\s*ఆర్డరింగ్", "website orders", out)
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

def get_agent_name() -> str:
    """Return single configured sales agent persona name (defaults to 'Kavitha')."""
    return (getattr(settings, "AGENT_NAME", None) or "Kavitha").strip() or "Kavitha"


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
            f"(shop, business, online, website, order, customer, stock, delivery, billing, plan, demo, price, call, free, minute, Instagram, WhatsApp, products, store, dashboard, MyShopzzy, {getattr(settings, 'AGENT_NAME', 'Kavitha')}, sir, madam) "
            "in English Latin script—never translate them and never use bookish, news-reader, or textbook Telugu. Never say 'నమస్కారం అండి', 'website visitor', 'అచ్ఛా', 'Achcha', 'ji', or 'haan'."
        ),
    },
    "Hindi": {
        "bcp47": "en-IN",
        "tts_voice": settings.SARVAM_TTS_SPEAKER_EN,
        "instruction": "The caller spoke Hindi. Understand completely and reply in simple, warm Indian English (no Hindi words like Achcha, ji, or haan).",
    },
}

_CODE_TO_LANGUAGE: Dict[str, str] = {
    "en": "English",
    "te": "Telugu",
    "hi": "English",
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
    """Return 'madam' ONLY if explicitly female in DB/lead record, 'అండి' if marked unsure, else default 'sir'. Never infer caller gender from customer speech ('Ma'am'/'Madam' addressed to Kavitha)."""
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
    return "sir"


def get_silence_check_prompt(language: str = "Telugu", honorific: str = "sir") -> str:
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    if language == "Telugu":
        return f"హలో? వినపడుతుందా {hon}?"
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

    agent_name = get_agent_name()
    if lang == "Telugu":
        return f"Hello {hon}, నేను MyShopzzy నుంచి {agent_name} మాట్లాడుతున్నా. మీరు మా Instagram reel చూసి e-commerce website కోసం enquiry చేశారు కదా?"
    return f"Hello{en_hon_comma} this is {agent_name} calling from MyShopzzy. You enquired about an e-commerce website after watching our Instagram reel, right{en_q_hon}?"


_DEFAULT_AGENT_NAME = get_agent_name()

GREETING_TEXTS: Dict[str, str] = {
    "English": f"Hello sir, this is {_DEFAULT_AGENT_NAME} calling from MyShopzzy. You enquired about an e-commerce website after watching our Instagram reel, right, sir?",
    "Telugu": f"Hello sir, నేను MyShopzzy నుంచి {_DEFAULT_AGENT_NAME} మాట్లాడుతున్నా. మీరు మా Instagram reel చూసి e-commerce website కోసం enquiry చేశారు కదా?",
}

OUTBOUND_GREETING_TEXTS: Dict[str, str] = dict(GREETING_TEXTS)

_LANGUAGE_SWITCH_HINTS = {
    "telugu": "Telugu",
    "తెలుగు": "Telugu",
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
    consecutive_failures: int = 2,
) -> str:
    """Return a truthful, call-state-aware fallback in the caller's active language when Gemini is unavailable."""
    active_lang = (call_state or {}).get("call_language") or language or "Telugu"
    demo_status = str((call_state or {}).get("demo_status") or "not_offered")
    demo_dt = str((call_state or {}).get("demo_datetime") or "").strip()
    logger.warning(
        "VOICE_FALLBACK_USED ts=%s reason=gemini_unavailable code=%s lang=%s demo_status=%s failures=%s",
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        code,
        active_lang,
        demo_status,
        consecutive_failures,
    )
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    en_hon = f" {hon}," if hon in {"sir", "madam"} else ","
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    if int(consecutive_failures or 0) <= 1:
        if active_lang == "Telugu":
            return f"Sorry {hon}, ఒకసారి మళ్ళీ చెప్తారా?"
        if active_lang == "Hindi":
            return f"Sorry {hi_hon}, एक बार फिर से बता सकते हैं?"
        return f"Sorry{en_hon} could you please repeat that once?"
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
        if is_perm and code != "GEMINI_QUOTA_EXCEEDED":
            return f"Sorry {hon}, ఇప్పుడు చిన్న system issue ఉంది. కావాలంటే మా MyShopzzy team నుంచి callback arrange చేయొచ్చా?"
        return f"Sorry {hon}, network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా."
    return f"Sorry{en_hon} the network is a bit slow right now. I will call you back in a minute."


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
    """Resolve concrete Telugu/English language; Hindi callers route to simple English."""
    validated = validate_language(requested_language, allow_auto=True)
    if validated == "Hindi":
        return "English"
    if validated != "Auto":
        return validated

    if text_sample:
        script_lang = detect_script_language(text_sample, default="")
        if script_lang == "Telugu":
            return "Telugu"
        if script_lang == "Hindi":
            return "English"

    if detected_code:
        short = detected_code.strip().lower().split("-")[0].split("_")[0]
        if short in _CODE_TO_LANGUAGE:
            mapped = _CODE_TO_LANGUAGE[short]
            return "English" if mapped == "Hindi" else mapped

    if text_sample:
        script_lang = detect_script_language(text_sample, default="")
        if script_lang == "English":
            return "English"

    if fallback_language in {"Telugu", "English"}:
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
                resolved = "English"
            elif _SHORT_ACK_ONLY_RE.match(sample) and fallback_language in {"Telugu", "English"}:
                resolved = fallback_language
        elif hi_words or short_code == "hi" or len(hinglish_hits) >= 2:
            resolved = "English"
        elif fallback_language == "Telugu" and not hi_words and short_code != "hi":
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
        elif has_hindi_mix or short_code == "hi":
            hint = (
                "The customer spoke Hindi. Understand everything completely and reply warmly in simple, everyday Indian English "
                "(strictly NO Hindi words like Achcha, ji, haan, or Devanagari script)."
            )
        elif resolved == "English" and fallback_language == "Telugu":
            hint = (
                "The caller replied in English. Follow them smoothly in simple, friendly Indian English for the rest of the call."
            )
        elif has_telugu_mix:
            hint = "Understand the mixed-language words seamlessly without asking the customer to translate or repeat."
        if resolved == "Hindi":
            resolved = "English"
        return {
            "response_language": resolved,
            "bcp47": SUPPORTED_LANGUAGES[resolved]["bcp47"],
            "is_mixed": has_telugu_mix and bool(latin_tokens),
            "code_mix_style": "auto_mixed" if has_telugu_mix else resolved.lower(),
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
            return {
                "response_language": "English",
                "bcp47": SUPPORTED_LANGUAGES["English"]["bcp47"],
                "is_mixed": True,
                "code_mix_style": "english_with_hindi_phrases",
                "code_mix_instruction": (
                    "The customer spoke in Hindi/Hinglish. Understand the complete meaning directly and reply naturally in simple, clear Indian English (zero Hindi words)."
                ),
            }

        return {
            "response_language": "English",
            "bcp47": SUPPORTED_LANGUAGES["English"]["bcp47"],
            "is_mixed": False,
            "code_mix_style": "english",
            "code_mix_instruction": "",
        }

    # Explicit Telugu (or fallback Hindi -> English) selected
    if validated == "Hindi":
        return {
            "response_language": "English",
            "bcp47": "en-IN",
            "is_mixed": False,
            "code_mix_style": "hindi_to_english",
            "code_mix_instruction": "The customer spoke Hindi. Understand completely and reply warmly in simple, everyday Indian English (strictly zero Hindi or Telugu words).",
        }
    if hi_words or short_code == "hi" or (len(hinglish_hits) >= 2 and not te_words):
        return {
            "response_language": "English",
            "bcp47": "en-IN",
            "is_mixed": True,
            "code_mix_style": "hindi_to_english",
            "code_mix_instruction": (
                "The customer spoke in Hindi/Hinglish. Understand completely and reply warmly in simple, everyday Indian English "
                "(strictly zero Hindi or Telugu words, no Devanagari or Telugu script)."
            ),
        }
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
    "mobile app",
    "app",
    "renewal",
    "renew",
    "after one year",
    "payment gateway",
    "gateway",
    "support",
    "edit",
    "billing",
    "cancel",
    "cancellation",
    "ready",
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
    ("orders_delivery", "orders, WhatsApp & shipping delivery (Shiprocket delivery tracking, abandoned order follow-up, coupons)"),
    ("pos_billing", "in-shop POS billing & management (cash, card, UPI, GST invoices, barcode scanner, inventory tracking)"),
    ("plans", "annual subscription plans (Pro one thousand nine hundred ninety-nine per year, Advance two thousand nine hundred ninety-nine per year)"),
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

_REACTION_WORD_GROUP = (
    r"(?:అయ్యో,?\s*(?:అది\s+)?చాలా\s+కష్టమే(?:\s+కదా)?|అయ్యో|wow,?\s*super|చాలా\s+సంతోషం|కదా|హా|అవును|అవునా|ఓకే|ఓహ్|హ్మ్|సరే(?:\s+సరే)?|ఓ,?\s*అలాగా|అలాగా|అర్థమైంది|చాలా\s+బాగుంది|మంచి\s+question|"
    r"super|great|oh\s+nice|nice(?:\s+to\s+\w+)?|sure|okay|ok|yes|yeah|right|i\s+see|got\s+it|understood|fair\s+point|good\s+question)"
)

_LEADING_REACTION_RE = re.compile(
    rf"^\s*{_REACTION_WORD_GROUP}(?:[\s,]*(?:sir|madam|అండి))?\s*[!.,।…]*\s*",
    re.IGNORECASE,
)

_REACTION_EXTRACT_RE = re.compile(
    rf"^\s*({_REACTION_WORD_GROUP}(?:[\s,]+(?:sir|madam|అండి))?)",
    re.IGNORECASE,
)

_REACTION_SENTENCE_ONLY_RE = re.compile(
    rf"^\s*{_REACTION_WORD_GROUP}(?:[\s,]*(?:sir|madam|అండి))?\s*[!.,।…]*\s*$",
    re.IGNORECASE,
)


def collapse_double_reactions_and_honorifics(
    text: str,
    *,
    max_honorifics: int = 1,
) -> str:
    """Enforce at most ONE opener reaction and at most ONE sir/madam/అండి honorific per reply."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", clean) if s.strip()]
    if sents:
        # Collapse stacked comma/space reactions at the start of sentence 0 (e.g. 'అవును, అర్థమైంది, ...')
        m_rx0 = _REACTION_EXTRACT_RE.match(sents[0])
        if m_rx0 and len(sents[0]) > m_rx0.end():
            rest0 = sents[0][m_rx0.end() :].lstrip(" ,!.")
            if rest0 and _REACTION_EXTRACT_RE.match(rest0):
                trimmed_rest0 = _LEADING_REACTION_RE.sub("", rest0, count=1).strip()
                if trimmed_rest0:
                    sents[0] = f"{m_rx0.group(1).strip()}, {trimmed_rest0}"
                else:
                    sents[0] = f"{m_rx0.group(1).strip()}."

        kept_sents: List[str] = []
        seen_reaction = False
        for idx, sent in enumerate(sents):
            is_rx_only = bool(_REACTION_SENTENCE_ONLY_RE.match(sent))
            has_lead_rx = bool(_REACTION_EXTRACT_RE.match(sent))
            if is_rx_only:
                if seen_reaction:
                    continue
                seen_reaction = True
                kept_sents.append(sent)
            elif has_lead_rx:
                if seen_reaction:
                    stripped = strip_leading_reaction(sent)
                    if stripped:
                        kept_sents.append(stripped)
                else:
                    seen_reaction = True
                    kept_sents.append(sent)
            else:
                kept_sents.append(sent)
        if kept_sents:
            clean = " ".join(kept_sents).strip()
    return _strip_extra_honorifics_in_text(clean, max_keep=max_honorifics)


def _expand_voice_search_query(clean_query: str) -> str:
    """Enrich short Tenglish/Telugu/Hindi queries with canonical MyShopzzy KB keywords for exact chunk recall."""
    q = (clean_query or "").strip()
    low = q.lower()
    extras: List[str] = []

    is_price_obj = any(k in low for k in ("too high", "expensive", "ఎక్కువ", "మెహంగా"))
    if (
        any(k in low for k in ("price", "pricing", "cost", "rate", "ధర", "రేటు", "ఎంత", "ప్రైస్", "कीमत", "कितना", "plan", "plans", "difference", "తేడా"))
        and not is_price_obj
    ):
        extras.append("annual subscription plans overview pro 1999 advance 2999 free trial 5 percent commission")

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
                raw_rest = _LEADING_REACTION_RE.sub("", out, count=1).strip()
                if not raw_rest:
                    return ""
                if len(raw_rest.split()) >= 4:
                    out = raw_rest[0].upper() + raw_rest[1:] if raw_rest[0].islower() else raw_rest

    if call_memory and not allow_closing:
        cust_tag_base = str(call_memory.get("customer_first_name") or "").strip()
        cur_turn_num = int(call_memory.get("assistant_turn_count", 0))
        last_name_turn = int(call_memory.get("last_name_turn", -99))
        if cust_tag_base and int(call_memory.get("name_used_count", 0)) >= 1 and (cur_turn_num - last_name_turn) < 2:
            out = re.sub(
                rf"^\s*{re.escape(cust_tag_base)}\s*(?:గారు|జీ|ji)?[,!\s]+",
                "",
                out,
                flags=re.IGNORECASE,
            ).strip()
            if out and out[0].islower():
                out = out[0].upper() + out[1:]
        used_qs = list(call_memory.get("used_questions") or [])
        used_sents_norm = {
            re.sub(r"\s+", " ", str(xs or "").strip().lower())
            for xs in (call_memory.get("used_sentences") or [])
            if xs
        }
        sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", out) if s.strip()]
        pres_norm = (preserve_suffix or "").strip()
        if len(sents) >= 2:
            deduped_sents: List[str] = []
            for s in sents:
                s_norm = re.sub(r"\s+", " ", s.lower()).strip()
                is_pres = bool(pres_norm and (pres_norm in s or s in pres_norm))
                if not is_pres and s_norm in used_sents_norm:
                    continue
                deduped_sents.append(s)
            if deduped_sents:
                sents = deduped_sents
                out = " ".join(sents).strip()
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


def _strip_extra_honorifics_in_text(text: str, *, max_keep: int = 1) -> str:
    """Ensure at most `max_keep` occurrences of sir/madam/అండి remain cleanly in one turn (keeps trailing/question honorific first)."""
    clean = (text or "").strip()
    if not clean:
        return ""
    hon_pat = re.compile(r"(?:,\s*)?\b(?:sir|madam)\b|(?:,\s*)?(?<![\u0C00-\u0C7F])అండి(?![\u0C00-\u0C7F])", re.IGNORECASE)
    matches = list(hon_pat.finditer(clean))
    if len(matches) <= max_keep:
        return clean
    drop_count = len(matches) - max(0, max_keep)
    out_parts: List[str] = []
    last_idx = 0
    for idx, m in enumerate(matches):
        if idx >= drop_count:
            break
        out_parts.append(clean[last_idx : m.start()])
        last_idx = m.end()
    out_parts.append(clean[last_idx:])
    collapsed = "".join(out_parts)
    collapsed = re.sub(r"\s+([,.!?।])", r"\1", collapsed)
    collapsed = re.sub(r"\s{2,}", " ", collapsed).strip(" ,")
    return collapsed or clean


def enforce_human_honorific_pacing(
    text: str,
    *,
    call_memory: Optional[Dict[str, Any]] = None,
    allow_frequency_trim: bool = True,
    stage_label: Optional[str] = None,
) -> str:
    """Never allow >1 honorific per turn, and on LLM turns enforce at most once every 2-3 turns."""
    clean = (text or "").strip()
    if not clean or stage_label == "STT_LOW_CONFIDENCE_REPEAT":
        return clean
    max_keep = 1
    if allow_frequency_trim and call_memory is not None:
        cur_turn = int(call_memory.get("assistant_turn_count", 0))
        last_hon_turn = int(call_memory.get("last_honorific_turn", -99))
        if (cur_turn - last_hon_turn) < 2:
            max_keep = 0
    return _strip_extra_honorifics_in_text(clean, max_keep=max_keep)


def record_call_phrases(
    text: str,
    call_memory: Optional[Dict[str, Any]],
    *,
    used_part: Optional[str] = None,
) -> None:
    """Record opener reaction, question, exact sentences, honorific/name cadence, and explain-mode section."""
    if not call_memory or not text:
        return
    cur_turn = int(call_memory.get("assistant_turn_count", 0)) + 1
    call_memory["assistant_turn_count"] = cur_turn
    if re.search(r"\b(?:sir|madam)\b|(?<![\u0C00-\u0C7F])అండి(?![\u0C00-\u0C7F])", text, flags=re.IGNORECASE):
        call_memory["last_honorific_turn"] = cur_turn
    used_rx = call_memory.setdefault("used_reactions", [])
    used_sents = call_memory.setdefault("used_sentences", [])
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
        if s and s.lower() not in {x.lower() for x in used_sents}:
            used_sents.append(s)
            if len(used_sents) > 40:
                del used_sents[:-40]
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
    if re.search(r"(?:రోజుకి\s+ఎన్ని|ఎన్ని\s+(?:orders?|deliver(?:y|ies))|how\s+many\s+(?:daily\s+)?(?:orders?|deliver(?:y|ies))|कितने\s+orders?)", text, flags=re.IGNORECASE) and "?" in text:
        asked_topics = call_memory.setdefault("asked_topics", [])
        if "volume" not in asked_topics:
            asked_topics.append("volume")
    cust_first = str(call_memory.get("customer_first_name") or "").strip()
    if cust_first and re.search(rf"\b{re.escape(cust_first)}\b", text, flags=re.IGNORECASE):
        call_memory["name_used_count"] = int(call_memory.get("name_used_count", 0)) + 1
        call_memory["last_name_turn"] = cur_turn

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
    "call చేయకండి",
    "नहीं चाहिए",
    "दिलचस्पी नहीं",
    "इंतरेस्ट नहीं",
    "कॉल मत",
    "व्यस्त हूँ",
)

_CONTINUE_TALKING_CUES = (
    "చెప్పండి",
    "మాట్లాడండి",
    "మాట్లాడొచ్చు",
    "కంటిన్యూ",
    "tell me",
    "go ahead",
    "continue",
)

_STRICT_REFUSAL_PHRASES = (
    "not interested",
    "no interest",
    "don't call",
    "do not call",
    "stop calling",
    "wrong number",
    "రాంగ్ నంబర్",
    "తప్పు నంబర్",
    "ఇంట్రెస్ట్ లేదు",
    "interest లేదు",
    "కాల్ చేయకండి",
    "call చేయకండి",
    "वద్దు, call చేయకండి",
    "వద్దు, కాల్ చేయకండి",
    "कॉल मत",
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

    # 0a. Polite decline / wrong number / stop calling respect check (mixed positive cues beat bare 'వద్దు')
    has_continue_cue = any(cue in lower for cue in _CONTINUE_TALKING_CUES)
    has_strict_refusal = any(phrase in lower for phrase in _STRICT_REFUSAL_PHRASES)
    if (
        "?" not in clean
        and (not has_continue_cue or has_strict_refusal)
        and (
            has_strict_refusal
            or (
                (any(phrase in lower for phrase in _DECLINE_PHRASES) or stripped in {"not now", "not right now"})
                and not any(exc in lower for exc in _OBJECTION_EXCEPTION_CUES)
                and not any(tok in lower for tok in ("free", "trial", "demo"))
            )
        )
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
        and not has_continue_cue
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

    # Fast-path discovery statements (e.g. "లేదు sir website.", "Orders WhatsApp through...") even without brand cues
    if (
        not _KB_INQUIRY_CUE_RE.search(clean)
        and "?" not in clean
        and (
            _DISCOVERY_WEBSITE_NO_RE.search(clean)
            or _DISCOVERY_WEBSITE_YES_RE.search(clean)
            or _DISCOVERY_CHANNELS_RE.search(clean)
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
    r"shopify|woocommerce|wordpress|wix|magento|opencart|dukaan|bikayi)\b|(?:website|వెబ్‌?సైట్)\s*ఉంది|वेबसाइट है)",
    re.IGNORECASE,
)
_DISCOVERY_WEBSITE_NO_RE = re.compile(
    r"(?:\b(no website|don'?t have (?:a |any )?(?:web)?site|do not have (?:a |any )?(?:web)?site|"
    r"haven'?t built|without (?:a )?(?:web)?site|no site yet|not yet|"
    r"website ledh?u|site ledh?u|website nahi(?: hai)?|site nahi(?: hai)?)\b|"
    r"(?:website|వెబ్‌?సైట్)\s*(?:ఏం|ఏమీ|అస్సలు|కూడా|ఇంకా)?\s*(?:లేదు|లేదండి|లేదమ్మా|లేదు\s*sir|లేదు\s*madam|లేదు\s*మేడం|లేదు\s*మామ్|లేవు|లేవండి)|"
    r"(?:^|[\s,.!?।])(?:లేదు|లేదండి|లేదమ్మా|లేవు)\s+(?:sir\s+|madam\s+|అండి\s+|మేడం\s+|మామ్\s+)?(?:website|వెబ్‌?సైట్)|"
    r"ఇంకా\s*లేదు|(?:^|[\s,.!?।])(?:లేదు|లేదండి|లేదమ్మా|లేదయ్యా|లేదమ్మ)(?:$|[\s,.!?।])|वेबसाइट नहीं)",
    re.IGNORECASE,
)

_UNCLEAR_SINGLE_FRAGMENT_RE = re.compile(
    r"^\s*(?:ఆ+|అ|ఉ|ఊ|ఎ|ఏ|ఇ|ఈ|మరో|ఇంకో|ఏమో|మాది|మాకు|మేము|నాకు|నేను|అది|ఇది|అంటే|కానీ)\s*[.!?।…]*\s*$"
)


def is_unclear_single_word_fragment(text: Optional[str]) -> bool:
    """Return True for unclear 1-word hesitation/fragment utterances like 'ఆ.' or 'మరో.' that should not start an agent turn."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return True
    return bool(_UNCLEAR_SINGLE_FRAGMENT_RE.match(clean))


def _recent_customer_answered_website(history: Optional[List[Dict[str, str]]], clean_query: str = "") -> Optional[str]:
    """Check current turn and last 3 customer messages for an explicit website yes/no answer."""
    cust_msgs = [
        str(m.get("content") or "").strip()
        for m in (history or [])
        if str(m.get("role", "")).lower() in {"user", "customer"} and (m.get("content") or "").strip()
    ][-3:]
    if clean_query:
        cust_msgs.append(clean_query.strip())
    for txt in reversed(cust_msgs):
        if _DISCOVERY_WEBSITE_NO_RE.search(txt):
            return "no"
        if _DISCOVERY_WEBSITE_YES_RE.search(txt):
            return "yes"
    return None


def _recent_customer_answered_channels(history: Optional[List[Dict[str, str]]], clean_query: str = "") -> List[str]:
    """Check current turn and last 3 customer messages for selling channel answers."""
    cust_msgs = [
        str(m.get("content") or "").strip()
        for m in (history or [])
        if str(m.get("role", "")).lower() in {"user", "customer"} and (m.get("content") or "").strip()
    ][-3:]
    if clean_query:
        cust_msgs.append(clean_query.strip())
    found: List[str] = []
    for txt in cust_msgs:
        low = txt.lower()
        if any(k in low for k in ("whatsapp", "వాట్సాప్")):
            found.append("WhatsApp")
        if any(k in low for k in ("instagram", "insta", "ఇన్‌స్టా")):
            found.append("Instagram")
        if any(k in low for k in ("offline", "shop", "దుకాణం", "షాపు", "షాప్", "store")):
            if not ("online store" in low and "offline" not in low and "shop" not in low.replace("myshopzzy", "")):
                found.append("shop")
    return list(dict.fromkeys(found))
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


def _normalize_stt_plan_aliases(low: str) -> str:
    """Normalize common STT mishearings like 'Fans-కి' / 'fans' in plan contexts to 'plans'."""
    if not low:
        return ""
    if "fan" in low and (
        re.search(r"\bfans?\s*[-\s]*(?:కి|కు|లో|గురించి)\b", low)
        or any(k in low for k in ("difference", "diff", "compare", "తేడా", "price", "cost", "rate", "plan", "pro", "advance"))
    ):
        return re.sub(r"\bfans?\b", "plans", low)
    return low


def _money_no_commission_line(hon: str = "sir") -> str:
    h = hon if hon in {"sir", "madam", "అండి"} else "sir"
    return f"మీ customers website లో కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది {h}, మేము commission తీసుకోము."


def _match_cached_voice_faq(
    *,
    query: str,
    language: str,
    honorific: str,
    kb_ready: bool,
    profile: Optional[Dict[str, Any]] = None,
    call_memory: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Return instant KB-grounded <=20-word answer for repeated common pricing/feature questions."""
    if not kb_ready or not query:
        return None
    clean = re.sub(r"\s+", " ", query.strip())
    words = clean.split()
    if len(words) > 12:
        return None
    low = _normalize_stt_plan_aliases(clean.lower())
    if any(bad in low for bad in ("too high", "expensive", "discount", "guarantee", "custom", "refund", "ఎక్కువ", "మెహంగా")):
        return None

    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    en_q_hon = f", {hon}" if hon in {"sir", "madam"} else ""
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    claims = load_sales_claims()
    intl_confirmed = bool((claims.get("international_plan") or {}).get("confirmed", False))
    answered_topics = set((call_memory or {}).get("answered_topics") or [])

    asks_diff = any(k in low for k in ("difference", "diff", "తేడా", "compare", "फर्क", "अंतर"))
    asks_trial = any(k in low for k in ("free trial", "trial", "ట్రయల్", "ट्रायल")) and not any(k in low for k in ("వద్దు", "చెప్పండి"))
    is_setup_time_or_renewal = any(
        k in low
        for k in ("ఎంత time", "how long", "ready అవుతుంది", "ఎన్ని నిమిషాల్లో", "renewal", "renew", "after one year")
    )
    has_plan_commit_without_price_q = bool(
        re.search(r"\b(?:pro|advance)\b(?:\s+plan)?\s*(?:okay|ok|సరే|చాలు|అయితే\s*ok|తో)", low)
    ) and "?" not in clean and not any(k in low for k in ("ఎంత", "price", "pricing", "cost", "charges", "rate", "fee", "ధర", "రేటు", "कितना"))
    asks_price = (not is_setup_time_or_renewal) and (not has_plan_commit_without_price_q) and any(
        k in low for k in ("price", "pricing", "plan", "cost", "charges", "rate", "fee", "ఎంత", "రేటు", "ధర", "कितना", "प्राइस", "प्लान")
    )
    asks_features = any(k in low for k in ("features", "what do you offer", "what does myshopzzy", "benefits", "ఏమేం", "ఫీచర్స్", "क्या मिलेगा", "फीचर्स"))

    has_pro = bool(re.search(r"\bpro\b|ప్రో", low))
    has_adv = bool(re.search(r"\badvance\b|అడ్వాన్స్", low))
    has_intl = any(k in low for k in ("international", "usd", "multi-currency", "abroad", "overseas", "వేరే దేశ"))

    _unlisted_plan_feats = ("employee permission", "employee", "permissions", "erp", "crm", "loyalty", "whatsapp bot", "ai ", "ai chatbot", "tally", "shipmozo", "multi-branch", "franchise")
    if (has_pro or has_adv or "plan" in low) and any(uf in low for uf in _unlisted_plan_feats):
        if language == "English":
            return f"I will show you the exact details in the demo{en_q_hon}."
        if language == "Hindi":
            return f"Demo में आपको exact दिखा दूँगी {hi_hon}।"
        return f"Demo లో exact గా చూపిస్తా {hon}."

    if asks_diff or (has_pro and has_adv):
        is_repeat_diff = "plan_difference" in answered_topics
        if call_memory is not None and "plan_difference" not in answered_topics:
            call_memory.setdefault("answered_topics", []).append("plan_difference")
        if language == "English":
            prefix = "Sir, " if hon == "sir" else ("Madam, " if hon == "madam" else "")
            if is_repeat_diff:
                return f"To keep it simple{en_q_hon}, Pro is enough if you sell in India. Advance adds international orders."
            return (
                f"{prefix}Pro covers online store, shop billing, delivery, and coupons. "
                f"Advance adds international orders and offer notifications, so Pro is enough in India{en_q_hon}."
            )
        if language == "Hindi":
            if is_repeat_diff:
                return f"सीधे शब्दों में कहें तो {hi_hon}, India में sell करना है तो Pro काफी है। विदेश के orders के लिए Advance।"
            return (
                f"{hi_hon}, Pro में online store, shop billing, delivery और coupons सब हैं। "
                "Advance में extra सिर्फ international orders और offer notifications मिलते हैं, India के लिए Pro काफी है।"
            )
        if is_repeat_diff:
            return f"Simple గా చెప్పాలంటే {hon}, India లో sell చేస్తే Pro చాలు. వేరే దేశాలకి కూడా అమ్మాలంటే Advance."
        return (
            f"Pro లోనే online store, shop billing, delivery ఇంకా coupons అన్నీ వస్తాయి {hon}. "
            "Advance లో extra గా వేరే దేశాల నుంచి orders, offer notifications ఉంటాయి, India లో sell చేస్తే Pro సరిపోతుంది."
        )

    if asks_trial:
        if language == "English":
            return f"We offer a fifteen days free trial with no card needed and up to twenty-five products, with five percent commission on trial sales{en_q_hon}. Paid Pro and Advance plans have no commission."
        if language == "Hindi":
            return f"Fifteen days का free trial है {hi_hon}, card नहीं चाहिए, twenty-five products तक रख सकते हैं, बस trial में five percent commission रहेगा। Pro और Advance में कोई commission नहीं है।"
        return f"Fifteen days free trial ఉంది {hon}, card అవసరం లేదు, twenty-five products వరకు పెట్టుకోవచ్చు, కాకపోతే trial లో five percent commission ఉంటుంది. Pro ఇంకా Advance paid plans లో commission ఉండదు."

    if any(k in low for k in ("price", "pricing", "cost", "charges", "rate", "fee", "ఎంత", "రేటు", "ధర", "कितना", "प्राइस")) or asks_features:
        if (has_pro or has_adv) and any(k in low for k in ("which features", "what features", "ఏ features", "features ఉంటాయి")):
            if language == "English":
                return f"I will show you the exact features for your business in the demo{en_q_hon}."
            if language == "Hindi":
                return f"Demo में आपके business के हिसाब से exact दिखा दूँगी {hi_hon}।"
            return f"Demo లో exact గా చూపిస్తా {hon}."

    asks_plain_feature_topic = (
        not asks_price
        and not asks_diff
        and not any(p in low for p in ("miss", "problem", "కష్ట", "time పో", "టైం పో"))
        and (
            asks_features
            or any(
                k in low
                for k in (
                    "pos", "billing", "shiprocket", "courier", "delivery", "parcel",
                    "inventory", "stock", "coupon", "discount", "abandoned", "cart",
                    "dashboard", "payment", "బిల్లింగ్", "డెలివరీ", "స్టాక్",
                )
            )
        )
    )
    if asks_plain_feature_topic:
        if profile and (profile.get("business_type") or profile.get("sales_channels") or profile.get("has_physical_shop")):
            return _build_tailored_features_reply(profile, language=language, honorific=hon, query=clean, call_memory=call_memory)
        if asks_features:
            return None
        return _build_tailored_features_reply(profile or {}, language=language, honorific=hon, query=clean, call_memory=call_memory)

    if asks_price:
        if has_intl and not has_pro and not has_adv:
            if intl_confirmed:
                if language == "English":
                    return f"International plan is nine thousand five hundred ninety-nine rupees per year for INR and USD multi-currency selling{en_q_hon}."
                if language == "Hindi":
                    return f"International plan साल का nine thousand five hundred ninety-nine rupees है, INR और USD multi-currency selling के लिए।"
                return f"International plan సంవత్సరానికి nine thousand five hundred ninety-nine rupees {hon}, INR ఇంకా USD లో sell చేయడానికి."
            if language == "English":
                return f"Advance plan covers international orders along with all Pro features for two thousand nine hundred ninety-nine rupees a year{en_q_hon}. I will show exact setup in the demo."
            return f"వేరే దేశాల నుంచి orders కోసం Advance plan ఉంది {hon}, సంవత్సరానికి two thousand nine hundred ninety-nine rupees. Demo లో exact గా చూపిస్తా."
        if language == "English":
            if "pricing" in answered_topics:
                return f"Simple summary{en_q_hon}: Pro is one thousand nine hundred ninety-nine rupees a year, and Advance is two thousand nine hundred ninety-nine."
            if call_memory is not None and "pricing" not in answered_topics:
                call_memory.setdefault("answered_topics", []).append("pricing")
            return (
                f"Pro plan is one thousand nine hundred ninety-nine rupees a year{en_q_hon}, about one sixty-seven a month. "
                "If you also want to sell internationally, Advance is two thousand nine hundred ninety-nine."
            )
        if language == "Hindi":
            if "pricing" in answered_topics:
                return f"सीधे शब्दों में {hi_hon}, Pro साल का one thousand nine hundred ninety-nine rupees और Advance two thousand nine hundred ninety-nine।"
            if call_memory is not None and "pricing" not in answered_topics:
                call_memory.setdefault("answered_topics", []).append("pricing")
            return (
                f"Pro plan साल का one thousand nine hundred ninety-nine rupees है {hi_hon}, यानी महीने का करीब one sixty-seven। "
                "अगर दूसरे देशों में भी बेचना हो तो Advance two thousand nine hundred ninety-nine है।"
            )
        if "pricing" in answered_topics:
            return f"Simple గా చెప్పాలంటే {hon}, Pro సంవత్సరానికి one thousand nine hundred ninety-nine rupees, Advance two thousand nine hundred ninety-nine."
        if call_memory is not None and "pricing" not in answered_topics:
            call_memory.setdefault("answered_topics", []).append("pricing")
        return (
            f"Pro plan సంవత్సరానికి one thousand nine hundred ninety-nine rupees {hon}, అంటే నెలకి దాదాపు one sixty-seven. "
            "వేరే దేశాలకి కూడా అమ్మాలంటే Advance two thousand nine hundred ninety-nine."
        )
    return None


def _build_tailored_features_reply(
    profile: Optional[Dict[str, Any]],
    *,
    language: str,
    honorific: str,
    query: str = "",
    call_memory: Optional[Dict[str, Any]] = None,
) -> str:
    """Build simple, benefit-first 2-4 sentence explanations without jargon (never bare POS/dashboard/inventory/variants/integration)."""
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    en_tail = f" {hon}" if hon in {"sir", "madam"} else ""
    prof = profile or {}
    biz = str(prof.get("business_type") or "").lower()
    channels = [str(c).lower() for c in (prof.get("sales_channels") or [])]
    has_shop = bool(prof.get("has_physical_shop") or prof.get("needs_pos") or "shop" in channels)
    q_low = (query or "").lower()
    already_said_money = bool(
        call_memory
        and (
            call_memory.get("no_website_pitched")
            or any("bank account కే వస్తుంది" in str(s) for s in (call_memory.get("used_sentences") or []))
        )
    )

    if language == "English":
        if any(k in q_low for k in ("pos", "billing", "bill", "gst")):
            return f"For customers who walk into your shop and buy offline, you can generate bills in this same app{en_tail}. You can accept cash, card, or UPI, and see all shop and online orders on one screen on your phone."
        if any(k in q_low for k in ("delivery", "shipping", "courier", "shiprocket", "shipmozo")):
            return f"When an order comes in, you can book courier delivery right from here{en_tail}, and track where the parcel is."
        if any(k in q_low for k in ("stock", "inventory", "స్టాక్")):
            return f"You can see right inside the app how much stock is left for every item{en_tail}."
        if any(k in q_low for k in ("abandoned", "cart")):
            return f"If someone selects items on your website and leaves without ordering, you can see their phone number and call them to take the order{en_tail}."
        if "jewel" in biz:
            return f"For your jewellery shop{en_tail}, you can put rings and chains in separate categories with up to ten photos and videos each. When customers pay online, money comes directly to your bank account."
        if any(k in biz for k in ("veg", "fruit", "grocery", "kirana")):
            return f"You can set one rate for half kg tomatoes and another rate for one kg on your website{en_tail}. All orders and sales appear on one screen on your phone, and customer online payments come directly to your account."
        if any(k in biz for k in ("cloth", "saree", "apparel", "footwear")):
            return f"You can list your clothes with separate rates for S, M, and L sizes{en_tail}. You can offer discount codes, and view all orders and sales on one screen on your phone."
        return f"Your customers see your products on your website and order directly{en_tail}. You can view all orders and sales on one screen on your phone, and money from online payments comes straight to your account."

    if language == "Hindi":
        if any(k in q_low for k in ("pos", "billing", "bill", "gst")):
            return f"दुकान पर आकर खरीदने वाले customers का bill भी आप इसी app से बना सकते हैं {hi_hon}। Phone की एक screen पर ही सारे orders और sales दिख जाते हैं।"
        return f"Website पर आप half kg और one kg या अलग-अलग sizes के rate रख सकते हैं {hi_hon}। एक screen पर ही सारे orders दिखते हैं और online payment का पैसा सीधे आपके account में आता है।"

    # Telugu / Tenglish (exact plain-word action sentences, zero unexplained jargon)
    if any(k in q_low for k in ("pos", "billing", "bill", "బిల్")):
        return (
            f"మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు {hon}. "
            f"మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు {hon}."
        )
    if any(k in q_low for k in ("delivery", "shipping", "courier", "shiprocket", "shipmozo", "డెలివరీ")):
        return (
            f"Order వస్తే courier ని ఇక్కడ నుంచే book చేయొచ్చు {hon}, parcel ఎక్కడ ఉందో కూడా చూడొచ్చు. "
            f"Customer కి order status కూడా automatic గా వెళ్తుంది."
        )
    if any(k in q_low for k in ("stock", "inventory", "స్టాక్")):
        return f"ఏ item ఎంత stock ఉందో app లోనే కనిపిస్తుంది {hon}."
    if any(k in q_low for k in ("abandoned", "cart")):
        return f"Website లో items select చేసి order చేయకుండా వెళ్ళిపోయినవాళ్ళ number కనిపిస్తుంది {hon}, call చేసి order తీసుకోవచ్చు."
    if any(k in q_low for k in ("coupon", "discount", "offer")):
        return f"Offers కోసం discount codes ఇవ్వొచ్చు {hon}."
    if any(k in q_low for k in ("bulk", "excel", "upload", "add", "యాడ్")):
        return f"వందల products ఉంటే ఒక Excel sheet లో పెట్టి ఒకేసారి upload చేయొచ్చు {hon}. ఏ item ఎంత stock ఉందో app లోనే కనిపిస్తుంది."
    if "jewel" in biz:
        extra_jwl = (
            f"Order వస్తే courier ని ఇక్కడ నుంచే book చేయొచ్చు {hon}, parcel ఎక్కడ ఉందో కూడా చూడొచ్చు."
            if already_said_money
            else _money_no_commission_line(hon)
        )
        return (
            f"మీ jewellery shop లో rings, chains లాంటి items అన్నీ photos ఇంకా videos తో website లో పెట్టొచ్చు {hon}. "
            + extra_jwl
            + f" మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు {hon}."
        )
    if any(k in biz for k in ("veg", "fruit", "grocery", "kirana")):
        extra_veg = (
            f"Order వస్తే courier ని ఇక్కడ నుంచే book చేయొచ్చు {hon}, parcel ఎక్కడ ఉందో కూడా చూడొచ్చు."
            if already_said_money
            else _money_no_commission_line(hon)
        )
        return (
            f"Tomatoes half kg కి ఒక rate, one kg కి ఒక rate పెట్టొచ్చు {hon}. "
            f"మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు {hon}, ఏ item ఎంత stock ఉందో app లోనే కనిపిస్తుంది. "
            + extra_veg
        )
    if any(k in biz for k in ("cloth", "saree", "apparel", "footwear")):
        extra_cloth = "" if already_said_money else (" " + _money_no_commission_line(hon))
        return (
            f"మీ clothing shop లో S, M, L size కి వేరు వేరు rate పెట్టొచ్చు {hon}. "
            f"Offers కోసం discount codes ఇవ్వొచ్చు {hon}, Order వస్తే courier ని ఇక్కడ నుంచే book చేయొచ్చు, parcel ఎక్కడ ఉందో కూడా చూడొచ్చు."
            + extra_cloth
        )

    parts = [
        f"మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు {hon}, ఏ item ఎంత stock ఉందో app లోనే కనిపిస్తుంది.",
    ]
    if not already_said_money:
        parts.append(_money_no_commission_line(hon))
    if has_shop:
        parts.append(f"మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు {hon}.")
    elif any(c in channels for c in ("instagram", "whatsapp")):
        parts.append(f"Website లో items select చేసి order చేయకుండా వెళ్ళిపోయినవాళ్ళ number కనిపిస్తుంది {hon}, call చేసి order తీసుకోవచ్చు.")
    else:
        parts.append(f"Offers కోసం discount codes ఇవ్వొచ్చు {hon}, Order వస్తే courier ని ఇక్కడ నుంచే book చేయొచ్చు.")
    return " ".join(parts[:3])


def _match_section4_rule_reply(
    query: str,
    *,
    profile: Optional[Dict[str, Any]],
    language: str,
    honorific: str,
    call_memory: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[str, str]]:
    """Return exact Section 4 reply tuple (stage_label, reply) for objections, AI disclosure, or Pro-plan-diff queries."""
    clean = (query or "").strip()
    low = _normalize_stt_plan_aliases(clean.lower())
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    en_tail = f", {hon}" if hon in {"sir", "madam"} else ""
    answered_topics = set((call_memory or {}).get("answered_topics") or [])

    if any(p in low for p in _AI_IDENTITY_PHRASES):
        if language == "English":
            return ("AI_IDENTITY_DISCLOSURE", f"I am MyShopzzy's AI assistant{en_tail}. If you'd like, I can arrange a call with someone from our team.")
        if language == "Hindi":
            return ("AI_IDENTITY_DISCLOSURE", f"मैं MyShopzzy का AI assistant हूँ {hi_hon}। चाहें तो हमारी team से किसी के साथ call arrange कर दूँगी।")
        return ("AI_IDENTITY_DISCLOSURE", f"నేను MyShopzzy AI assistant ని {hon}. కావాలంటే మా team నుంచి ఒకరితో call arrange చేస్తా.")

    _unlisted_plan_feats = ("employee permission", "employee", "permissions", "erp", "crm", "loyalty", "whatsapp bot", "ai ", "ai chatbot", "tally", "shipmozo", "multi-branch", "franchise")
    if (re.search(r"\b(?:pro|advance)\b|ప్రో|అడ్వాన్స్|plan", low)) and any(uf in low for uf in _unlisted_plan_feats):
        if language == "English":
            return ("PLAN_FEATURE_UNKNOWN", f"I will show you the exact details in the demo{en_tail}.")
        if language == "Hindi":
            return ("PLAN_FEATURE_UNKNOWN", f"Demo में exact दिखा दूँगी {hi_hon}।")
        return ("PLAN_FEATURE_UNKNOWN", f"Demo లో exact గా చూపిస్తా {hon}.")

    if any(k in low for k in ("difference", "diff", "తేడా", "compare", "फर्क", "अंतर")) or (
        re.search(r"\bpro\b|ప్రో", low) and re.search(r"\badvance\b|అడ్వాన్స్", low)
    ):
        is_repeat_diff = "plan_difference" in answered_topics
        if call_memory is not None and "plan_difference" not in answered_topics:
            call_memory.setdefault("answered_topics", []).append("plan_difference")
        if language == "English":
            prefix = "Sir, " if hon == "sir" else ("Madam, " if hon == "madam" else "")
            if is_repeat_diff:
                return (
                    "PLAN_DIFFERENCE",
                    f"To keep it simple{en_tail}, Pro is enough if you sell in India. Advance adds international orders.",
                )
            return (
                "PLAN_DIFFERENCE",
                f"{prefix}Pro covers online store, shop billing, delivery, and coupons. "
                f"Advance adds international orders and offer notifications, so Pro is enough in India{en_tail}.",
            )
        if language == "Hindi":
            if is_repeat_diff:
                return (
                    "PLAN_DIFFERENCE",
                    f"सीधे शब्दों में कहें तो {hi_hon}, India में sell करना है तो Pro काफी है। विदेश के orders के लिए Advance।",
                )
            return (
                "PLAN_DIFFERENCE",
                f"{hi_hon}, Pro में online store, shop billing, delivery और coupons सब हैं। "
                "Advance में extra सिर्फ international orders और offer notifications मिलते हैं, India के लिए Pro काफी है।",
            )
        if is_repeat_diff:
            return (
                "PLAN_DIFFERENCE",
                f"Simple గా చెప్పాలంటే {hon}, India లో sell చేస్తే Pro చాలు. వేరే దేశాలకి కూడా అమ్మాలంటే Advance.",
            )
        return (
            "PLAN_DIFFERENCE",
            f"Pro లోనే online store, shop billing, delivery ఇంకా coupons అన్నీ వస్తాయి {hon}. "
            "Advance లో extra గా వేరే దేశాల నుంచి orders, offer notifications ఉంటాయి, India లో sell చేస్తే Pro సరిపోతుంది.",
        )

    if any(k in low for k in ("free trial", "trial", "ట్రయల్", "ट्रायल")):
        if language == "English":
            return (
                "FREE_TRIAL_INFO",
                f"We offer a fifteen days free trial with no card needed and up to twenty-five products, with five percent commission on trial sales{en_tail}. Paid Pro and Advance plans have no commission.",
            )
        if language == "Hindi":
            return (
                "FREE_TRIAL_INFO",
                f"Fifteen days का free trial है {hi_hon}, card नहीं चाहिए, twenty-five products तक रख सकते हैं, बस trial में five percent commission रहेगा। Pro और Advance में कोई commission नहीं है।",
            )
        return (
            "FREE_TRIAL_INFO",
            f"Fifteen days free trial ఉంది {hon}, card అవసరం లేదు, twenty-five products వరకు పెట్టుకోవచ్చు, కాకపోతే trial లో five percent commission ఉంటుంది. Pro ఇంకా Advance plans లో మాత్రం commission ఉండదు {hon}.",
        )

    if ("pro" in low or "advance" in low) and any(
        k in low for k in ("which features", "what features", "ఏ features", "features ఉంటాయి", "in the pro", "pro లో", "advance లో")
    ):
        if language == "English":
            return ("PLAN_FEATURES_UNSPECIFIED", f"I will show you exact plan details in the demo{en_tail}.")
        if language == "Hindi":
            return ("PLAN_FEATURES_UNSPECIFIED", f"Demo में exact दिखा दूँगी {hi_hon}।")
        return ("PLAN_FEATURES_UNSPECIFIED", f"Demo లో exact గా చూపిస్తా {hon}.")

    if any(k in low for k in ("price ఎక్కువ", "costly", "expensive", "రేటు ఎక్కువ", "too high", "too expensive", "మరీ ఎక్కువ")):
        if language == "English":
            return ("OBJECTION_PRICE", f"I understand{en_tail}. Pro works out to less than six rupees a day. Have a look at the demo once and decide.")
        if language == "Hindi":
            return ("OBJECTION_PRICE", f"समझ सकती हूँ {hi_hon}। Pro दिन के छह रुपये से भी कम पड़ता है। एक बार demo देखकर decide कीजिए।")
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

    if any(k in low for k in ("gateway", "razorpay", "stripe", "cashfree", "payu")) and any(
        k in low for k in ("ఏది", "ఏవి", "which", "support", "name", "list")
    ):
        if language == "English":
            return (
                "PAYMENT_GATEWAY_WHICH",
                f"You can connect your own payment gateway{en_tail}, and money comes directly to your bank account. I will confirm the exact supported gateways for you in the demo.",
            )
        if language == "Hindi":
            return (
                "PAYMENT_GATEWAY_WHICH",
                f"आप अपना खुद का payment gateway connect कर सकते हैं {hi_hon}। कौन से exact gateways supported हैं वो मैं confirm करके demo में बता दूँगा।",
            )
        return (
            "PAYMENT_GATEWAY_WHICH",
            f"మీ own payment gateway connect చేసుకోవచ్చు {hon}. {_money_no_commission_line(hon)} Exact గా ఏ gateways ఉంటాయో demo లో చెప్తా {hon}.",
        )

    if any(k in low for k in ("commission", "కమీషన్")) and any(k in low for k in ("ఉంటుందా", "ఉందా", "ఉంటాయా", "ఎంత", "percentage", "trial")):
        claims = load_sales_claims()
        has_comm = bool((claims.get("no_commission") or {}).get("confirmed", False))
        has_gw = bool((claims.get("gateway_note") or {}).get("confirmed", True))
        if has_comm and has_gw:
            return (
                "CONFIRMED_NO_COMMISSION",
                f"{_money_no_commission_line(hon)} Fifteen days free trial లో మాత్రం five percent commission ఉంటుంది. {claims['gateway_note']['text']}",
            )
        if has_gw:
            return ("CONFIRMED_GATEWAY_NOTE", claims["gateway_note"]["text"])

    if any(k in low for k in ("gateway", "payment charges", "hidden charges", "extra charges", "extra fee", "కమీషన్", "commission", "no commission", "zero commission")) and any(
        k in low for k in ("ఉంటుందా", "ఉంటాయా", "ఎంత", "percentage", "charges", "charge", "extra", "fee", "gateway", "commission")
    ):
        claims = load_sales_claims()
        has_comm = bool((claims.get("no_commission") or {}).get("confirmed", False))
        has_gw = bool((claims.get("gateway_note") or {}).get("confirmed", True))
        if has_comm and has_gw:
            if "gateway" in low or "extra" in low or "charges" in low:
                return ("CONFIRMED_GATEWAY_NOTE", f"{_money_no_commission_line(hon)} {claims['gateway_note']['text']}")
            return ("CONFIRMED_NO_COMMISSION", f"{_money_no_commission_line(hon)} {claims['gateway_note']['text']}")
        if has_gw:
            return ("CONFIRMED_GATEWAY_NOTE", claims["gateway_note"]["text"])

    if not ("?" in clean) and any(k in low for k in ("manage చేయ", "time పోతుంది", "కష్టం", "కష్టంగా", "problem", "hard to manage", "time consuming")) and not any(
        w in low for w in ("price", "busy", "వద్దు", "interest")
    ):
        prof = profile or {}
        if prof.get("has_website") == "no" and prof.get("business_type"):
            biz_disp = _format_business_slot(prof.get("business_type"))
            return (
                "PAIN_POINT_SOLUTION",
                f"అవును {hon}, కష్టమే! మా MyShopzzy లో మీ {biz_disp} కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది. "
                "Orders అన్నీ WhatsApp లో వెతకక్కర్లేదు, అన్నీ ఒకే screen లో కనిపిస్తాయి, ఎవరు order చేశారు, ఎంత, address అన్నీ. "
                + _money_no_commission_line(hon),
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
            f"{get_agent_name().lower()} మాట్లాడుతున్నా",
            "మాట్లాడుతున్నా",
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
        agent_nm = get_agent_name()
        opening_step_hint = (
            "Caller asked who is calling. Answer in one short sentence matching their language: "
            f"'MyShopzzy నుంచి {agent_nm} మాట్లాడుతున్నా {hon}. మీరు website లో online store గురించి details ఇచ్చారు కదా, ఒక two minutes మాట్లాడొచ్చా {hon}?' "
            f"(or in English: 'This is {agent_nm} from MyShopzzy{',' + en_hon_tail if en_hon_tail else ''}. You shared details on our website—can we talk for two minutes{en_hon_tail}?')"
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
    if any(k in lower for k in ("international", "usd", "dollar", "multi-currency", "abroad", "export", "overseas", "notification")):
        plan_hint = "Advance Plan (₹2,999/year) — everything in Pro plus international orders and web push notifications, zero commission"
    else:
        plan_hint = "Pro Plan (₹1,999/year, ~₹167/month) — unlimited products, POS billing, Shiprocket, coupons, zero commission"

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


_FORBIDDEN_BARE_JARGON_RE = re.compile(
    r"\b(?:POS|integration|integrations|inventory|dashboard|variants?)\b",
    re.IGNORECASE,
)

_QUESTION_VERB_RE = re.compile(
    r"(?:ఉందా|ఉన్నాయా|ఉన్నారా|ఉంటుందా|ఉంటుంది|ఉంటాయా|ఉంటాయి|ఉంటారా|ఉంటారు|ఉంటాము|వస్తాయి|వస్తుంటాయి|వస్తున్నాయి|"
    r"చేస్తున్నారు|చేస్తున్నారా|చేయొచ్చు|చేయొచ్చా|చేస్తా|చేస్తాం|చేయమంటారా|చేస్తారు|చేశారు|"
    r"చూపిస్తా|చూపిస్తారా|చూపించమంటారా|చూపించొచ్చా|చూస్తారా|చూడొచ్చు|చెప్తారా|చెప్పండి|చెప్పగలరా|"
    r"తీసుకుంటున్నారు|తీసుకుంటారా|తీసుకోవచ్చా|పెట్టొచ్చు|పెట్టొచ్చా|అవుతుంది|అవుతుందా|కావాలి|కావాలా|"
    r"కనిపిస్తుంది|పడతాయి|పడుతుందా|అమ్ముతారు|పోతుంది|రన్|మాట్లాడొచ్చా|గుర్తుందా|వీలవుతుందా|వినపడుతుందా|"
    r"పడుతున్నారా|వెళ్తుందా|చేసుకుంటున్నారా|అయ్యిందా|పేరు\s+ఏంటి|"
    r"\b(?:do|does|did|is|are|was|were|can|could|would|will|should|have|has|had|get|run|sell|want|need|take|show|call|help|hear|talk|speak|work)\b|"
    r"हैं|है|करते|मिलते|बना|सकते|चाहिए|बताइए|रहे|चल|होगा|होगी)",
    re.IGNORECASE,
)


def _sentence_has_plain_explanation(sent: str, term: str) -> bool:
    low = (sent or "").lower()
    t = term.lower()
    if t == "pos":
        return "bill generate చేయొచ్చు" in low or "generate bills" in low or "bill बना" in low
    if t in {"integration", "integrations"}:
        return ("book చేయొచ్చు" in low and "parcel" in low) or ("courier" in low and "track" in low)
    if t == "inventory":
        return ("stock" in low and ("కనిపిస్తుంది" in low or "app" in low or "left" in low))
    if t == "dashboard":
        return ("screen" in low and "orders" in low) or ("ఒకే screen లో" in low)
    if t.startswith("variant"):
        return ("rate" in low and ("half kg" in low or "one kg" in low or "size" in low)) or ("కి ఒక rate" in low)
    return True


def find_unexplained_jargon_terms(text: str) -> List[str]:
    """Return bare jargon terms (POS, integration, inventory, dashboard, variants) lacking plain explanation in the same sentence."""
    hits: List[str] = []
    for sent in re.split(r"(?<=[.!?।])\s+", (text or "").strip()):
        if not sent:
            continue
        for m in _FORBIDDEN_BARE_JARGON_RE.finditer(sent):
            term = m.group(0)
            if not _sentence_has_plain_explanation(sent, term):
                hits.append(term)
    return hits


def explain_technical_jargon_in_plain_words(
    text: str,
    *,
    honorific: str = "sir",
    language: str = "Telugu",
    profile: Optional[Dict[str, Any]] = None,
) -> str:
    """Replace bare technical words (POS, dashboard, inventory, variants, integration, payment gateway, abandoned cart, shop billing) with plain spoken actions."""
    clean = (text or "").strip()
    if not clean:
        return ""
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    biz = str((profile or {}).get("business_type") or "").lower()
    if language != "Telugu":
        out = re.sub(r"\bPOS\b(?:\s+billing)?", "app billing for walk-in shop customers", clean, flags=re.IGNORECASE)
        out = re.sub(r"\bdashboard\b", "one screen on your phone for all orders and sales", out, flags=re.IGNORECASE)
        out = re.sub(r"\binventory(?:\s+tracking)?\b", "stock count for every item in the app", out, flags=re.IGNORECASE)
        out = re.sub(r"\bvariants?\b", "separate prices by weight or size", out, flags=re.IGNORECASE)
        out = re.sub(r"\bintegrations?\b", "courier booking and tracking right here", out, flags=re.IGNORECASE)
        return out

    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", clean) if s.strip()]
    rewritten: List[str] = []
    for sent in sents:
        s_out = sent
        low = s_out.lower()
        # Only replace if the sentence contains jargon without already using the user-friendly action line
        if re.search(r"\bPOS\b", s_out, re.IGNORECASE) and not _sentence_has_plain_explanation(s_out, "POS"):
            if len(s_out.split()) <= 14:
                s_out = f"మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు {hon}."
            else:
                s_out = re.sub(r"\bPOS(?:\s+billing)?\b", "shop కి offline గా వచ్చి కొనేవాళ్ళకి app లో bill generate చేయడం", s_out, flags=re.IGNORECASE)
        if re.search(r"\bshop\s+billing\b", s_out, re.IGNORECASE):
            s_out = re.sub(r"\bshop\s+billing\b", "offline గా వచ్చి కొనేవాళ్ళకి కూడా app లో bill generate చేయడం", s_out, flags=re.IGNORECASE)
        if re.search(r"\bdashboard\b", s_out, re.IGNORECASE) and not _sentence_has_plain_explanation(s_out, "dashboard"):
            s_out = re.sub(r"(?:ఒకే\s+)?dashboard(?:\s+లో(?:\s+కనిపిస్తాయి|\s+వస్తాయి)?)?", "మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు", s_out, flags=re.IGNORECASE)
        if re.search(r"\binventory\b", s_out, re.IGNORECASE) and not _sentence_has_plain_explanation(s_out, "inventory"):
            s_out = f"ఏ item ఎంత stock ఉందో app లోనే కనిపిస్తుంది {hon}." if len(s_out.split()) <= 12 else re.sub(r"\binventory(?:\s+tracking)?\b", "ఏ item ఎంత stock ఉందో చూడటం", s_out, flags=re.IGNORECASE)
        if re.search(r"\bvariants?\b", s_out, re.IGNORECASE) and not _sentence_has_plain_explanation(s_out, "variants"):
            if any(k in biz for k in ("cloth", "saree", "apparel")):
                s_out = f"S, M, L sizes కి వేరు వేరు rate పెట్టొచ్చు {hon}."
            else:
                s_out = f"Tomatoes half kg కి ఒక rate, one kg కి ఒక rate పెట్టొచ్చు {hon}."
        if re.search(r"\bintegrations?\b", s_out, re.IGNORECASE) and not _sentence_has_plain_explanation(s_out, "integration"):
            s_out = f"Order వస్తే courier ని ఇక్కడ నుంచే book చేయొచ్చు {hon}, parcel ఎక్కడ ఉందో కూడా చూడొచ్చు."
        if re.search(r"\babandoned\s+cart\b", s_out, re.IGNORECASE):
            s_out = f"Website లో items select చేసి order చేయకుండా వెళ్ళిపోయినవాళ్ళ number కనిపిస్తుంది {hon}, call చేసి order తీసుకోవచ్చు."
        if re.search(r"\bpayment\s+gateway\b", s_out, re.IGNORECASE) and "charges" not in low:
            s_out = f"Customer online లో pay చేస్తే డబ్బు నేరుగా మీ account కి వస్తుంది {hon}."
        rewritten.append(s_out.strip())
    return re.sub(r"\s{2,}", " ", " ".join(rewritten)).strip()


def find_incomplete_agent_questions(text: str) -> List[str]:
    """Return any '?' sentence that is under 4 words or lacks a verb."""
    bad: List[str] = []
    for sent in re.split(r"(?<=[.!?।])\s+", (text or "").strip()):
        s = sent.strip()
        if "?" not in s:
            continue
        words = [w for w in re.sub(r"[?!.,।]", " ", s).split() if w]
        if len(words) < 4 or not _QUESTION_VERB_RE.search(s):
            bad.append(s)
    return bad


def ensure_complete_agent_questions(
    text: str,
    *,
    honorific: str = "sir",
    language: str = "Telugu",
) -> str:
    """Expand any telegraphic question fragments into complete natural spoken sentences with a verb."""
    clean = (text or "").strip()
    if not clean or "?" not in clean:
        return clean
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", clean) if s.strip()]
    fixed: List[str] = []
    for s in sents:
        if "?" not in s:
            fixed.append(s)
            continue
        low = s.lower()
        words = [w for w in re.sub(r"[?!.,।]", " ", s).split() if w]
        if language == "Telugu":
            if re.search(r"^(?:మరి\s+)?(?:రోజుకి|రోజూ)\s+ఎన్ని\s+orders\s*(?:sir|madam|అండి)?\s*\?$", s, re.IGNORECASE):
                s = f"రోజుకి ఎన్ని orders వస్తుంటాయి {hon}?"
            elif re.search(r"^(?:మీది\s+|మీరు\s+)?ఏ\s+business\s*(?:sir|madam|అండి)?\s*\?$", s, re.IGNORECASE):
                s = f"మీరు ఏ business చేస్తున్నారు {hon}?"
            elif re.search(r"^(?:మీకు\s+)?(?:ఇప్పటికే\s+)?(?:ఏమైనా\s+)?website\s+ఉందా\s*(?:sir|madam|అండి)?\s*\?$", s, re.IGNORECASE) and len(words) < 5:
                s = f"మీకు ఇప్పటికే ఏమైనా website ఉందా {hon}?"
            elif len(words) < 4 or not _QUESTION_VERB_RE.search(s):
                if "time" in low or "రోజు" in low or "ఎప్పుడు" in low:
                    s = f"మీకు ఏ time లో call చేస్తే వీలవుతుంది {hon}?"
                elif "demo" in low:
                    s = f"మీకు ఒకసారి free demo చూపించమంటారా {hon}?"
                elif "order" in low:
                    s = f"రోజుకి ఎన్ని orders వస్తుంటాయి {hon}?"
                elif "business" in low or "shop" in low:
                    s = f"మీరు ఏ business చేస్తున్నారు {hon}?"
                elif "website" in low:
                    s = f"మీకు ఇప్పటికే ఏమైనా website ఉందా {hon}?"
                elif not _QUESTION_VERB_RE.search(s):
                    stem = s.rstrip("? ").strip()
                    s = f"{stem} గురించి చెప్తారా {hon}?"
        elif len(words) < 4:
            if "order" in low:
                s = f"How many orders do you get daily{', ' + hon if hon in {'sir', 'madam'} else ''}?"
            elif "website" in low:
                s = f"Do you already have a website{', ' + hon if hon in {'sir', 'madam'} else ''}?"
            elif "business" in low:
                s = f"What kind of business do you run{', ' + hon if hon in {'sir', 'madam'} else ''}?"
        fixed.append(s)
    return re.sub(r"\s{2,}", " ", " ".join(fixed)).strip()


def _sanitize_voice_text_rules(
    text: str,
    *,
    honorific: str = "sir",
    language: Optional[str] = None,
    convert_all_digits: bool = True,
) -> str:
    """Enforce claims guard, zero digits/₹, no Hindi words, locked honorific, plain jargon, complete questions, and max-1 ellipsis."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    from app.services.sarvam_tts_service import prepare_for_speech

    clean = _repair_broken_telugu(_scrub_unconfirmed_claims(clean))
    clean = prepare_for_speech(clean, language=language or "Telugu", for_tts=False, convert_all_digits=convert_all_digits)
    clean = explain_technical_jargon_in_plain_words(clean, honorific=hon, language=language or "Telugu")
    clean = ensure_complete_agent_questions(clean, honorific=hon, language=language or "Telugu")
    clean = re.sub(r"\bclothing\s*(?:&|and)\s*apparel\b", "clothing shop", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bమీ\s+మీ\s+(shop|store|business)\b", r"మీ \1", clean, flags=re.IGNORECASE)
    clean = re.sub(r"నమస్కారం\s+అండి[!,.\s]*", f"Hello {hon}, ", clean)
    clean = re.sub(r"\b(?:web(?:site)?\s+visitor|web\s+voice\s+visitor)\b", "customer", clean, flags=re.IGNORECASE)
    # Remove all Hindi words and Devanagari characters (agent supports Telugu & English only)
    clean = re.sub(r"(?:అచ్ఛా|అచ్చా)[!,.\s]*", "", clean)
    clean = re.sub(r"\b(?:achch?a|haan)\b[!,.\s]*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[\u0900-\u0BFF\u0C80-\u1FFF\u3000-\u9FFF]+", " ", clean)
    # Limit '…' pause to at most once per turn (replace extra '…' with ',')
    if clean.count("…") > 1:
        first_e = clean.find("…")
        clean = clean[: first_e + 1] + clean[first_e + 1 :].replace("…", ",")
    # Enforce single locked honorific (never mix sir and madam in one call)
    if hon == "sir":
        clean = re.sub(r"\b(?:madam|ma'?am)\b", "sir", clean, flags=re.IGNORECASE)
    elif hon == "madam":
        clean = re.sub(r"\bsir\b", "madam", clean, flags=re.IGNORECASE)
    clean = re.sub(r"([a-zA-Z\u0C00-\u0C7F]{2,}[.!?])([\u0C00-\u0C7FA-Z])", r"\1 \2", clean)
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
    joined_san = " ".join(fixed_sents).strip()
    return collapse_double_reactions_and_honorifics(joined_san, max_honorifics=1)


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
    """Estimate spoken Kavitha audio seconds (calibrates Telugu vs English tokens at pace=1.0)."""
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


_INVALID_BUSINESS_SUBSTRS = (
    "లో", "-లో", "website", "వెబ్", "offline", "online", "whatsapp", "instagram",
    "orders", "డెలివరీ", "చూస్తా", "price", "demo", "లేదు", "ఏం", "ఉందా", "కాదు", "అవును", "హా", "order",
    "మామూలే", "కదా", "అంతే", "ఏమో", "తెలీదు", "సరే", "ఓకే",
)


def _is_invalid_business_type(val: Optional[str]) -> bool:
    """Return True if extracted business_type looks like channel/postposition text (e.g. 'offline లో and -లో')."""
    raw = re.sub(r"\s+", " ", (val or "").strip())
    if not raw or len(raw) <= 2:
        return True
    low = raw.lower()
    if low in {"retail business", "shop", "store", "unknown", "none", "and"}:
        return True
    if re.search(r"(?:^|[\s\-])(?:లో|కి|కు|తో|గా)(?=$|[\s\-])|\band\b|\boffline\b|\bwebsite\b", low):
        return True
    return any(tok in low for tok in _INVALID_BUSINESS_SUBSTRS)


def _extract_business_type_with_source(text: str) -> Tuple[str, str, bool]:
    """Return (crm_label, natural_spoken_phrase, matched_known_category)."""
    clean = (text or "").strip()
    low = clean.lower()
    mapping = [
        (("vegetable", "vegetables", "veggies", "కూరగాయలు", "వెజిటబుల్", "వెజిటేబుల్స్", "సబ్జీ", "सब्जी"), ("Vegetables Shop", "vegetables")),
        (("fruit", "fruits", "పండ్లు"), ("Fruits Shop", "fruits")),
        (("saree", "sarees", "boutique", "బట్టలు", "clothing", "clathing", "clothin", "clothes", "garment", "garments", "textile", "apparel", "fashion", "कपड़े"), ("Clothing & Apparel", "clothing")),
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
            return label_pair[0], label_pair[1], True
    stripped = re.sub(
        r"^(?:మాది|నాది|మాకు|నాకు|మేము|నేను|our|my|i\s+run|we\s+run|we\s+have|it\s+is|a|an)\s+",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(
        r"(?:[\s\-–]*(?:లో|కి|కు|తో|గా)\b|\b(?:అండి|sir|madam|చేస్తున్నాము|చేస్తున్నాం|ఉంది|లేదు|లేదండి|ఏం|ఏమీ|website|వెబ్‌?సైట్|online|offline|and|through|via|by|instagram|whatsapp|price|demo|yes|no|ok|okay|shop|store|business)\b)",
        " ",
        stripped,
        flags=re.IGNORECASE,
    )
    short_phrase = " ".join(stripped.split()[:3]).strip(" .,!?-")
    if _is_invalid_business_type(short_phrase):
        return ("Retail Business", "shop", False)
    label = short_phrase.title()
    spoken = short_phrase.lower()
    return label, spoken, False


def extract_business_type_label(text: str) -> Tuple[str, str]:
    """Return (crm_label, natural_spoken_phrase) extracted from customer business reply."""
    lbl, spoken, _matched = _extract_business_type_with_source(text)
    return lbl, spoken


def _format_business_slot(business_type: Optional[str]) -> str:
    """Return a clean Telugu/English spoken business noun for pitch templates (fallback: 'shop')."""
    raw_bt = str(business_type or "").strip()
    low_bt = raw_bt.lower()
    if _is_invalid_business_type(raw_bt) or low_bt in {"retail business", "shop", "store", "unknown", "none"}:
        return "shop"
    if "cloth" in low_bt or "saree" in low_bt or "apparel" in low_bt or "fashion" in low_bt:
        return "clothing shop"
    if "vegetable" in low_bt or "veggie" in low_bt:
        return "vegetables shop"
    if "jewel" in low_bt:
        return "jewellery store"
    if "grocery" in low_bt or "kirana" in low_bt:
        return "grocery store"
    if "fruit" in low_bt:
        return "fruits shop"
    return raw_bt.lower()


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
    r"(?:pro|advance|international)\s*(?:plan\s*)?(?:తో|okay|ok|సరే|అయితే\s*ok|కావాలి|చాలు)|"
    r"\b(?:go\s+ahead|want\s+to\s+buy|ready\s+to\s+buy|subscribe|take\s+(?:this|the|pro|advance)\s+plan|continue\s+with)\b|"
    r"अच्छा\s*लगा|लेना\s*है|खरीदना\s*है|शुरू\s*करते\s*हैं)",
    re.IGNORECASE,
)


def _is_buying_signal(text: str, *, call_state: Optional[Dict[str, Any]] = None) -> bool:
    clean = (text or "").strip()
    low = clean.lower()
    if not clean:
        return False
    if "?" in clean or any(k in low for k in ("ఎంత", "price", "cost", "రేటు", "ధర", "difference", "తేడా", "which features", "features")):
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
    awaiting_business: bool = False,
    awaiting_website: bool = False,
    awaiting_orders: bool = False,
    awaiting_name: bool = False,
) -> Dict[str, Any]:
    """Zero-latency multilingual heuristic extractor capturing multiple facts from one customer sentence."""
    clean = (text or "").strip()
    low = clean.lower()
    updates: Dict[str, Any] = {}
    if not clean:
        return updates

    m_name_phrase = re.search(
        r"(?:నా\s*పేరు|మంచి\s*పేరు|పేరు|my\s+name\s+is|this\s+is|i\s+am|i'm|call\s+me|నేను|मेरा\s+नाम)\s*[:.,\-–—\s]*\s*([A-Za-z\u0C00-\u0C7F\u0900-\u097F]{2,24})",
        clean,
        re.IGNORECASE,
    )
    if m_name_phrase or awaiting_name or re.match(r"^\s*[A-Za-z\u0C00-\u0C7F]{2,20}\s+(?:sir|madam|గారు|అండి)\s*[.!?।]*$", clean, re.IGNORECASE):
        cand_name = extract_clean_customer_name_from_utterance(clean)
        if cand_name:
            updates["name"] = cand_name

    # Only set business_type from the business question (with a real business phrase), a known category match, or an explicit business statement
    biz_label, _, matched_cat = _extract_business_type_with_source(clean)
    has_biz_signal = bool(
        _DISCOVERY_BUSINESS_RE.search(clean)
        or any(k in low for k in ("shop ఉంది", "store ఉంది", "business ఉంది", "షాప్ ఉంది", "షాపు ఉంది"))
    )
    is_explicit_biz_stmt = bool(
        re.search(r"(?:^|\s)(?:మాది|నాది|our\s+business|my\s+business|we\s+run|i\s+run)\b", low)
        or any(k in low for k in ("business చేస్తున్నా", "business ఉంది"))
    )
    looks_like_channel_reply = bool(
        awaiting_orders
        or (
            any(k in low for k in ("offline", "whatsapp", "instagram", "through", "ద్వారా"))
            and not matched_cat
            and not is_explicit_biz_stmt
        )
    )
    existing_bt = str((existing or {}).get("business_type") or "").strip()
    has_valid_existing_bt = bool(existing_bt) and not _is_invalid_business_type(existing_bt) and existing_bt != "Retail Business"
    if (
        (matched_cat or (awaiting_business and has_biz_signal) or is_explicit_biz_stmt)
        and not looks_like_channel_reply
        and biz_label
        and biz_label != "Retail Business"
        and not _is_invalid_business_type(biz_label)
        and not (
            _DISCOVERY_WEBSITE_NO_RE.search(clean)
            and not matched_cat
        )
    ):
        if not has_valid_existing_bt or matched_cat or is_explicit_biz_stmt or awaiting_business:
            updates["business_type"] = biz_label

    if any(k in low for k in ("shop", "store", "dukaan", "dukan", "షాపు", "షాప్", "దుకాణం", "physical", "offline", "walk-in", "walk in", "counter")):
        if not ("online store" in low and "shop" not in low.replace("myshopzzy", "") and "offline" not in low and "physical" not in low):
            updates["has_physical_shop"] = True

    m_city = _KNOWN_LOCATION_RE.search(clean)
    if m_city:
        updates["location"] = m_city.group(1).strip().title()

    platform = extract_website_platform(clean)
    if platform:
        updates["website_platform"] = platform
        updates["has_website"] = "yes"
    elif _DISCOVERY_WEBSITE_NO_RE.search(clean) or (
        ("website" in low or "వెబ్" in low) and any(k in low for k in ("లేదు", "లేదండి", "లేదమ్మా", "మేడం", "మామ్", "ఏమీ లేదు", "no", "not yet", "లేవు"))
    ) or (
        awaiting_website
        and re.match(r"^\s*(?:లేదు|లేదండి|లేదమ్మా|లేదయ్యా|లేదమ్మ|లేవు|లేవండి|కాదండి|కాదు|ఏమీ\s*లేదు|no+|nope|not\s+yet)(?:$|\s|[,.\?!।])", clean, re.IGNORECASE)
    ):
        updates["has_website"] = "no"
    elif _DISCOVERY_WEBSITE_YES_RE.search(clean) or (
        awaiting_website
        and re.match(r"^\s*(?:ఉంది|ఉందండి|అవును|అవునండి|yes+|yeah+|haan+|है)(?:$|\s|[,.\?!।])", clean, re.IGNORECASE)
        and "shop" not in low
        and "దుకాణం" not in low
    ):
        updates["has_website"] = "yes"

    channels: List[str] = []
    if any(k in low for k in ("whatsapp", "వాట్సాప్", "व्हाट्सएप")):
        channels.append("WhatsApp")
    if any(k in low for k in ("instagram", "insta", "ఇన్‌స్టా", "इंस्टाग्राम")):
        channels.append("Instagram")
    if any(
        k in low
        for k in (
            "shop ఉంది", "shop కూడా ఉంది", "shop లో", "store ఉంది", "store కూడా ఉంది", "store లో",
            "physical shop", "walk-in", "walk in", "offline", "షాపు లో", "షాపు ఉంది",
            "షాప్ ఉంది", "దుకాణంలో", "దుకాణం ఉంది", "కిరాణా షాప్",
        )
    ):
        channels.append("shop")
    if updates.get("has_website") == "yes" or (existing and existing.get("has_website") == "yes" and "website" in low):
        channels.append("website")
    if channels:
        updates["sales_channels"] = list(dict.fromkeys(channels))

    m_ord = re.search(r"\b(\d{1,5}\+?)\s*(?:orders?|ఆర్డర్లు|వరకు\s*orders?)\b", low)
    if not m_ord and awaiting_orders:
        m_ord = re.match(
            r"^\s*(?:సుమారు|దాదాపు|around|about|approx(?:imately)?)?\s*(\d{1,5}\+?)\s*(?:వరకు|దాకా|అండి|sir|madam|orders?|రోజుకి)?\s*[.!?।]*$",
            clean,
            re.IGNORECASE,
        )
    if m_ord:
        updates["orders_per_day"] = m_ord.group(1)
        updates["product_count"] = m_ord.group(1)
    else:
        for t_word, t_num in (("పది", "10"), ("ఇరవై", "20"), ("ముప్పై", "30"), ("నలభై", "40"), ("యాభై", "50"), ("అరవై", "60"), ("డెబ్బై", "70"), ("ఎనభై", "80"), ("తొంభై", "90"), ("వంద", "100")):
            if t_word in low and (awaiting_orders or any(w in low for w in ("order", "orders", "delivery", "deliveries", "రోజూ", "రోజు"))):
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
    "sir", "madam", "my", "name", "is", "hello", "okay", "yes", "no",
    "నా", "పేరు", "నేను", "మీ", "అని", "అండి", "గారు", "ఇది", "అది", "లేదు", "అవును", "హా",
}


def extract_clean_customer_name_from_utterance(text: str) -> Optional[str]:
    """Strip Telugu/English/Hindi intro phrases, punctuation, and honorifics to return clean customer name."""
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return None
    m = re.search(
        r"(?:నా\s*పేరు|మంచి\s*పేరు|పేరు|my\s+name\s+is|this\s+is|i\s+am|i'm|call\s+me|నేను|मेरा\s+नाम)\s*[:.,\-–—\s]+\s*([A-Za-z\u0C00-\u0C7F\u0900-\u097F]{2,24}(?:\s+[A-Za-z\u0C00-\u0C7F\u0900-\u097F]{2,24})?)",
        raw,
        re.IGNORECASE,
    )
    cand = m.group(1) if m else raw
    cand = re.sub(
        r"(?:(?<=^)|(?<=[\s.,!?।\-]))(?:నా\s*పేరు|మంచి\s*పేరు|పేరు|నేను|my\s+name\s+is|this\s+is|i\s+am|call\s+me|గారు|sir|madam|అండి|అని|జీ|ji)(?=$|[\s.,!?।\-])",
        " ",
        cand,
        flags=re.IGNORECASE,
    )
    cand = re.sub(r"[.,!?।:;\"'`]+", " ", cand)
    cand = re.sub(r"\s+", " ", cand).strip()
    if not cand:
        return None
    tokens = [t for t in cand.split() if len(t) >= 2]
    while tokens and tokens[0].lower() in _NON_PERSON_NAME_WORDS:
        tokens.pop(0)
    while tokens and tokens[-1].lower() in _NON_PERSON_NAME_WORDS:
        tokens.pop()
    if not (1 <= len(tokens) <= 2):
        return None
    cleaned = " ".join(tokens)
    if not _is_plausible_person_name(cleaned):
        return None
    if cleaned.lower() in _GENERIC_CALLER_NAMES or cleaned.lower() in {get_agent_name().lower(), "kavitha", "tarun", "priya", "sir", "madam", "కాదు", "లేదు", "number"}:
        return None
    return cleaned.title() if cleaned.isascii() else cleaned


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
            if key == "business_type" and _is_invalid_business_type(str(val)):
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
            f"GOAL (STEP 4): Business={_format_business_slot(biz)}{loc_note}{ch_note}. React in 1 short phrase ONLY about {_format_business_slot(biz)} (NEVER mention Instagram, WhatsApp, or channels the customer did not say; coming from our ad does NOT mean they sell on Instagram). Then ask ONLY: 'మీకు ఇప్పటికే ఏమైనా website ఉందా {hon}?' STRICTLY NEVER skip this website question and NEVER offer a demo yet.",
        )

    if hw == "yes" and not platform:
        return (
            5,
            "GOAL_DISCOVER_WEBSITE_PLATFORM",
            f"GOAL (STEP 4 - WEBSITE PLATFORM): Business={_format_business_slot(biz)} already has a website (DO NOT ask if they have a website). Ask ONLY which platform it is on and whether orders are coming well ({hon}).",
        )

    if hw == "no" and not channels:
        return (
            5,
            "GOAL_DISCOVER_CHANNELS",
            f"GOAL (STEP 4 - ORDERS CHANNEL): Business={_format_business_slot(biz)}, has_website=no are ALREADY KNOWN (NEVER ask about business or website). Ask ONLY how they get orders right now, e.g. 'మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు {hon}, Instagram లోనా, WhatsApp లోనా?'",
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
        biz_slot = _format_business_slot(biz)
        has_offline = bool(profile.get("has_physical_shop") or profile.get("needs_pos") or any(str(c).lower() == "shop" for c in channels))
        offline_pos_line = f" మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు {hon}." if has_offline else ""
        money_line = _money_no_commission_line(hon)
        pitch_phrase = (
            f"అలాగా {hon}! MyShopzzy లో మీ {biz_slot} కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది. {money_line}{offline_pos_line}"
            if instant_ok
            else f"మా MyShopzzy లో మీ {biz_slot} కి coding ఏమీ లేకుండా సొంత online website పెట్టుకోవచ్చు {hon}.{offline_pos_line}"
        )
        known_parts = [p for p in [f"business={biz_slot}", f"location={loc}" if loc else "", f"has_website={hw}", f"channels={', '.join(channels)}" if channels else ""] if p]
        follow_up = (
            ""
            if (orders_day or problem or "volume" in (call_memory.get("asked_topics") or []))
            else f" Optionally ask 1 complete spoken question with a verb on daily orders volume like 'రోజుకి ఎన్ని orders వస్తుంటాయి {hon}?' (NEVER re-ask {', '.join(known_parts)})."
        )
        if not orders_day and not problem:
            call_memory.setdefault("asked_topics", []).append("volume")
        return (
            6,
            "GOAL_PITCH_AND_BENEFIT",
            f"GOAL (STEP 5/6): ALREADY KNOWN ({', '.join(known_parts)}) — NEVER ask any of these again! Include this exact pitch: '{pitch_phrase}' Simple plain-action benefit rules (NEVER use bare POS, dashboard, inventory, variants, integration, payment gateway): WhatsApp/Instagram -> 'మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు'; Jewellery -> rings, chains with ten photos + videos; Vegetables/Grocery -> 'Tomatoes half kg కి ఒక rate, one kg కి ఒక rate పెట్టొచ్చు'; Physical shop -> 'మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు'. Never say 'in Pro plan' or 'in Advance plan'.{follow_up}{demo_guard}",
        )

    if not problem and not orders_day and needs_pos is None and needs_delivery is None and "volume" not in (call_memory.get("asked_topics") or []):
        call_memory.setdefault("asked_topics", []).append("volume")
        return (
            6,
            "GOAL_DISCOVER_PROBLEM",
            f"GOAL (STEP 6): Business={biz}, channels={', '.join(channels)}, website={hw} are KNOWN — NEVER re-ask! Ask ONLY 1 complete spoken question with a verb like 'రోజుకి ఎన్ని orders వస్తుంటాయి {hon}?' or 'ఎక్కువ time దేనికి పోతుంది {hon}?' (NEVER fragmented like 'రోజుకి ఎన్ని orders?').{demo_guard}",
        )

    return (
        6,
        "GOAL_SOLUTION",
        f"GOAL (STEP 6/7): Business={biz}, location={loc or 'unknown'}, website={hw}, channels={', '.join(channels)}, problem={problem or 'growth'}. Explain 1-2 features ONLY as what the owner can DO (NEVER bare POS/dashboard/inventory/variants/integration/abandoned cart/payment gateway; say 'ఒక screen లో orders, sales అన్నీ చూడొచ్చు', 'app లోనే bill generate చేయొచ్చు', 'stock ఎంత ఉందో కనిపిస్తుంది', 'half kg, one kg వేరు rate పెట్టొచ్చు'), agree + solve any difficulty in the same turn, NEVER re-ask known facts, and NEVER claim features belong to Pro or Advance plan.{demo_guard}",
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
    has_continue_cue = any(c in low for c in _CONTINUE_TALKING_CUES)
    has_strict_refusal = any(p in low for p in _STRICT_REFUSAL_PHRASES)
    is_decline = is_wrong_number or has_strict_refusal or (
        not has_continue_cue
        and (
            route == "polite_decline"
            or (any(p in low for p in ("వద్దు", "not interested", "no interest", "don't call", "do not call")) and not any(tok in low for tok in ("free", "trial", "demo")))
        )
    )
    is_ambiguous_vaddu = (not is_decline) and ("వద్దు" in low) and not has_continue_cue
    is_busy = (not has_continue_cue) and (
        route == "polite_busy"
        or any(
            p in low
            for p in (
                "busy", "బిజీ", "later", "తర్వాత", "time లేదు", "టైమ్ లేదు", "కుదరదు",
                "meeting", "driving", "call later", "free గా లేను", "not now", "व्यस्त",
            )
        )
    )
    does_not_remember = bool(_ENQUIRY_NOT_REMEMBERED_RE.search(clean))
    has_question = bool(
        "?" in clean
        or _KB_INQUIRY_CUE_RE.search(clean)
        or any(k in low for k in ("ఎక్కడి నుంచి", "ఎవరు", "who is calling", "which company", "क्या काम", "कौन बोल", "features", "feature", "ఫీచర్స్", "price", "ఎంత"))
    )

    if is_wrong_number:
        call_memory["prev_stage_before_end"] = stage
        call_memory["call_ended"] = True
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

    if is_ambiguous_vaddu:
        call_memory["stage"] = max(2, stage)
        return {
            "mode": "scripted",
            "stage": call_memory["stage"],
            "stage_label": "STAGE_2_CLARIFY_CONTINUE",
            "reply": f"ఇప్పుడు మాట్లాడొచ్చా {hon}?",
            "call_ended": False,
        }

    if is_decline:
        call_memory["prev_stage_before_end"] = stage
        call_memory["call_ended"] = True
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
                f"ठीक है {hi_h}, मैं आपको {cb_time} call करूँगी। Thank you!"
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
                    f"कोई बात नहीं {hi_h}। आप कब free रहेंगे? मैं तभी call करूँगी।"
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
                    f"कोई बात नहीं {hi_h}। आप कब free रहेंगे? मैं तभी call करूँगी।"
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
        discovery_done_now = bool(profile.get("business_type")) and str(profile.get("has_website") or "unknown").lower() in {"yes", "no"}
        call_memory["stage"] = 6 if discovery_done_now else max(stage, 4 if profile.get("business_type") else 3)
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


_NEGATED_DAY_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"(?:ఎల్లుండి|day\s+after\s+tomorrow|parso)\s*(?:కాదు|లేను|కుదరదు|ఉండను|రాను|not|no|nahi)", "day_after"),
    (r"(?:not|no)\s+(?:day\s+after\s+tomorrow)", "day_after"),
    (r"(?:రేపు|tomorrow|kal)\s*(?:కాదు|లేను|కుదరదు|ఉండను|రాను|not|no|nahi)", "tomorrow"),
    (r"(?:not|no)\s+(?:tomorrow)", "tomorrow"),
    (r"(?:ఈ\s*రోజు|today|aaj)\s*(?:కాదు|లేను|కుదరదు|ఉండను|రాను|not|no|nahi)", "today"),
    (r"(?:not|no)\s+(?:today)", "today"),
)

_LINE_CHECK_OR_CONFUSED_RE = re.compile(
    r"^\s*(?:hello+|hellow+|hallo|హలో|హెలో|వినపడుతుందా|వినబడుతుందా|audible\??|can you hear me\??)"
    r"(?:\s+(?:sir|madam|అండి|జీ))?\s*[.!?।]*$",
    re.IGNORECASE,
)

_ANNOYED_CUSTOMER_RE = re.compile(
    r"(?:చెప్పాను\s*కదా|చెప్పా\s*కదా|already\s*చెప్పా|నేను\s*ఏం\s*చెప్పాను|ఏం\s*చెప్పా|"
    r"(?:నేను\s*ఏం\s*చెప్పాను.*\s*)?నువ్వేం\s*మాట్లాడుతున్నావ్|అదేం\s*మాట్లాడుతున్నావ్|ఎన్ని\s*సార్లు|మళ్ళీ\s*అదే|"
    r"\b(?:i\s+already\s+told|already\s+said|not\s+listening)\b)",
    re.IGNORECASE,
)

_CONFUSED_CUSTOMER_RE = re.compile(
    r"(?:\b(?:i\s+)?(?:can'?t|cannot|don'?t|do\s+not|didn'?t)\s+understand\b|"
    r"\bwhat\s+are\s+you\s+(?:saying|talking)\b|"
    r"అర్థం\s*(?:కాలేదు|కావట్లేదు|కావడం\s*లేదు)|అర్థమవ్వలేదు|"
    r"ఏం\s*మాట్లాడుతున్నారు|ఏమి\s*మాట్లాడుతున్నారు|"
    r"समझ\s*नहीं\s*(?:आया|आ\s*रहा)|क्या\s*बोल\s*रहे)",
    re.IGNORECASE,
)


def _strip_negated_days(low: str) -> Tuple[str, List[str]]:
    """Strip negated day phrases like 'రేపు లేను' or 'not tomorrow' and return cleaned text + negated labels."""
    cleaned = low
    negated: List[str] = []
    for pat, label in _NEGATED_DAY_PATTERNS:
        if re.search(pat, cleaned, flags=re.IGNORECASE):
            if label not in negated:
                negated.append(label)
            cleaned = re.sub(pat, " ", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip(), negated


def _has_broken_telugu(text: str) -> bool:
    """Detect broken Telugu particles, split matras, replacement chars, or repeated postpositions."""
    if not text:
        return False
    if "\ufffd" in text:
        return True
    if re.search(r"[\u0C15-\u0C39\u0C58-\u0C5A]\s+[\u0C01-\u0C03\u0C3E-\u0C4D\u0C55-\u0C56\u0C62-\u0C63]", text):
        return True
    if re.search(r"(?:\b|(?<=^))(?:నేను|మీరు|ఇది|అది)\s+గా(?=\s+(?:చెప్తా|చెప్తాను|చూపిస్తా|ఉంటా|చేస్తా))", text):
        return True
    if re.search(r"(?<=\s)(కి|లో|గా|తో|ని)\s+\1(?=\s|[.!?,]|$)", text):
        return True
    return False


def _repair_broken_telugu(text: str) -> str:
    """Repair split vowel signs, broken dangling particles, typos, and stray symbols."""
    out = (text or "").replace("\ufffd", "")
    out = re.sub(r"([\u0C15-\u0C39\u0C58-\u0C5A])\s+([\u0C01-\u0C03\u0C3E-\u0C4D\u0C55-\u0C56\u0C62-\u0C63])", r"\1\2", out)
    out = re.sub(r"(?:నేను|మీరు|ఇది|అది)\s+గా(?=\s+(?:చెప్తా|చెప్తాను|చూపిస్తా|ఉంటా|చేస్తా))", lambda m: m.group(0).split()[0], out)
    out = re.sub(r"(?<=\s)(కి|లో|గా|తో|ని)\s+\1(?=\s|[.!?,]|$)", r"\1", out)
    out = re.sub(r"\bwebsite\s+ఉదా\b", "website ఉందా", out, flags=re.IGNORECASE)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def extract_stt_day_time_plan(
    text: str,
    *,
    now_ist: Optional[datetime] = None,
    honorific: str = "sir",
    language: str = "Telugu",
) -> Dict[str, Any]:
    """Deterministic raw STT parser run before routing/LLM for day (ignoring negated days), time, and plan commitment."""
    clean = (text or "").strip()
    low = clean.lower()
    cleaned_for_day, negated_days = _strip_negated_days(low)
    day_res = resolve_demo_day_ist(cleaned_for_day, now_ist=now_ist) if cleaned_for_day else {"status": "unrecognized"}
    target_d = day_res.get("date") if day_res.get("status") == "valid" else None
    time_res = resolve_demo_time_ist(
        clean,
        target_date=target_d,
        now_ist=now_ist,
        honorific=honorific,
        language=language,
    )
    plan_key = _extract_plan_interest(clean) if _is_buying_signal(clean) or re.search(r"\b(?:pro|advance)\b(?:\s+plan)?\s*(?:okay|ok|సరే|చాలు)", low) else None
    parsed = {
        "day": day_res if day_res.get("status") == "valid" else None,
        "negated_days": negated_days,
        "time": time_res if time_res.get("status") in {"valid", "ambiguous_times", "vague", "outside_hours", "past_today"} else None,
        "plan": plan_key,
    }
    logger.info(
        "STT_DAY_TIME_PARSE raw=%r day=%s negated_days=%s time_status=%s time=%s plan=%s",
        clean,
        day_res.get("iso_date") if day_res.get("status") == "valid" else None,
        negated_days,
        time_res.get("status"),
        time_res.get("time_24h") if time_res.get("status") == "valid" else time_res.get("options"),
        plan_key,
    )
    return parsed


def _rephrase_last_question(
    last_q: Optional[str],
    *,
    call_memory: Dict[str, Any],
    profile: Dict[str, Any],
    hon: str,
    language: str,
) -> str:
    """Return the pending question in fresh words (never repeating identical text)."""
    stage = int(call_memory.get("stage", 2))
    demo_st = str(call_memory.get("demo_state") or "idle")
    last_low = (last_q or "").lower()
    used_qs = {str(q).strip().lower() for q in (call_memory.get("used_questions") or []) if q}
    is_en = language == "English"
    is_hi = language == "Hindi"
    if demo_st in {"step_day", "step_time", "step_exact_time"} or "time" in last_low or "రోజు" in last_low:
        alters = (
            [f"Which day and time works best for a quick call{', ' + hon if hon in {'sir', 'madam'} else ''}?", f"When would be convenient for me to call you back{', ' + hon if hon in {'sir', 'madam'} else ''}?"]
            if is_en
            else [
                f"మీకు ఏ రోజు ఏ time లో మాట్లాడటం వీలవుతుంది {hon}?",
                f"Call చేయడానికి మీకు ఏ time బాగుంటుంది {hon}?",
                f"మళ్ళీ ఎప్పుడు call చేస్తే మీకు convenient గా ఉంటుంది {hon}?",
            ]
        )
    elif demo_st == "offered" or "demo" in last_low or "డెమో" in last_low:
        alters = (
            [f"Would you like me to arrange a quick free demo for your store{', ' + hon if hon in {'sir', 'madam'} else ''}?", f"Can we show you a ten-minute live demo of how it works{', ' + hon if hon in {'sir', 'madam'} else ''}?"]
            if is_en
            else [
                f"మీ business కి online store ఎలా పనిచేస్తుందో ఒకసారి free demo చూపించమంటారా {hon}?",
                f"ఒక పది నిమిషాల free demo arrange చేయమంటారా {hon}?",
            ]
        )
    elif demo_st == "step_ask_name" or "పేరు" in last_low or "name" in last_low:
        alters = (
            [f"May I know your good name{', ' + hon if hon in {'sir', 'madam'} else ''}?", f"Could you share your name so I note it down{', ' + hon if hon in {'sir', 'madam'} else ''}?"]
            if is_en
            else [f"మీ మంచి పేరు చెప్తారా {hon}?", f"మీ పేరు ఏంటో ఒకసారి చెప్తారా {hon}?", f"నేను ఏ పేరుతో note చేసుకోవాలి {hon}?"]
        )
    elif not profile.get("enquiry_confirmed") and stage <= 1:
        alters = [
            f"మీరు website కోసం మా దగ్గర enquiry పెట్టారు కదా {hon}, ఇప్పుడు మాట్లాడొచ్చా?",
            f"Online store గురించి enquiry చేశారు కదా {hon}, గుర్తుందా?",
        ]
    elif not profile.get("free_now") and stage <= 2:
        alters = [f"ఇప్పుడు ఒక రెండు నిమిషాలు మాట్లాడొచ్చా {hon}?", f"మీకు ఇప్పుడు మాట్లాడటానికి time ఉందా {hon}?"]
    elif not profile.get("business_type"):
        alters = (
            [f"What kind of business do you run{', ' + hon if hon in {'sir', 'madam'} else ''}?", f"What items do you sell at your shop{', ' + hon if hon in {'sir', 'madam'} else ''}?"]
            if is_en
            else [
                f"మీరు ఏ business రన్ చేస్తున్నారు {hon}?",
                f"మీ షాప్ లో ఏం అమ్ముతారు {hon}?",
                f"మీరు ఏ రకమైన business చేస్తున్నారు {hon}?",
            ]
        )
    elif str(profile.get("has_website") or "unknown").lower() not in {"yes", "no"}:
        alters = (
            [f"Do you already have an online website for your shop{', ' + hon if hon in {'sir', 'madam'} else ''}?", f"Are you using any website right now for your store{', ' + hon if hon in {'sir', 'madam'} else ''}?"]
            if is_en
            else [
                f"ఇప్పటికే మీ షాప్ కి website ఏమైనా ఉందా {hon}?",
                f"ప్రస్తుతం మీ దగ్గర online website ఉందా {hon}?",
                f"మీ business కి ఇప్పటికే online store ఏమైనా నడుస్తోందా {hon}?",
            ]
        )
    elif not profile.get("sales_channels"):
        alters = [
            f"ఇప్పుడు customers నుంచి orders ఎలా తీసుకుంటున్నారు {hon}?",
            f"ప్రస్తుతం sales shop లోనా లేదా phone లోనా తీసుకుంటున్నారు {hon}?",
            f"మీ customers ఎక్కువగా ఏ విధంగా orders ఇస్తున్నారు {hon}?",
        ]
    elif not (profile.get("orders_per_day") or profile.get("product_count")):
        alters = [
            f"రోజుకి దాదాపు ఎన్ని orders వస్తుంటాయి {hon}?",
            f"మీకు రోజుకి ఎన్ని orders దాకా వస్తుంటాయి {hon}?",
        ]
    else:
        alters = (
            [f"Would you like to see a quick free demo for your store{', ' + hon if hon in {'sir', 'madam'} else ''}?"]
            if is_en
            else [
                f"మీ business కి ఒకసారి free demo చూపించమంటారా {hon}?",
                f"మీ shop కి ఇవి ఎలా ఉపయోగపడతాయో free demo లో చూపించమంటారా {hon}?",
            ]
        )

    for cand in alters:
        c_low = cand.strip().lower()
        if c_low != last_low and c_low not in used_qs:
            return cand
    for cand in alters:
        if cand.strip().lower() != last_low:
            return cand
    return alters[-1]


def resolve_demo_day_ist(
    text: str,
    *,
    now_ist: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Parse customer day expression using Asia/Kolkata today (ignoring negated days) and enforce Monday-Saturday slots."""
    now = _get_ist_now(now_ist)
    today = now.date()
    raw_low = (text or "").strip().lower()
    low, _negated = _strip_negated_days(raw_low)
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
    """Parse exact or vague customer time expressions, handle o'clock/stray STT prefixes/two-time ambiguity, and enforce DEMO_HOURS (10:00-19:00)."""
    now = _get_ist_now(now_ist)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    low = (text or "").strip().lower()
    # Ignore stray STT numbering prefix before a real sentence (e.g. "8. Tomorrow 5 o'clock" -> "tomorrow 5 o'clock")
    # Preserve number pairs like "5. 7 o'clock" where another digit immediately follows "5."
    low = re.sub(r"^\s*\d{1,2}\s*\.\s+(?=[a-z\u0C00-\u0C7F\u0900-\u097F])", "", low)
    # Normalize STT transcription "5K" / "5k" -> "5 కి" and handle "o'clock-కి" / "o'clock కి" / "o'clock"
    low = re.sub(r"(?i)(?<!\w)(\d{1,2})\s*k(?![a-z])", r"\1 కి", low)
    low = re.sub(r"(?i)(\d{1,2})\s*o['’`]?\s*clock(?:[-\s]*(?:కి|కు|లో))?", r"\1 కి", low)
    # Strip explicit month dates like "16 december" / "december 16" so they are never mistaken for clock hours
    _month_pat = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)"
    low_for_times = re.sub(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_month_pat}\b", " ", low)
    low_for_times = re.sub(rf"\b{_month_pat}\s+\d{{1,2}}(?:st|nd|rd|th)?\b", " ", low_for_times)

    is_morning = bool(
        re.search(r"\b(?:morning|subah)\b|(?:\b|\d)a\.?m\.?\b", low)
        or any(k in low for k in ("ఉదయం", "పొద్దున", "మొర్నింగ్", "సుబహ్"))
    )
    is_afternoon = bool(
        re.search(r"\b(?:afternoon|after\s+lunch|dopahar)\b", low)
        or any(k in low for k in ("మధ్యాహ్నం", "lunch తర్వాత"))
    )
    is_evening = bool(
        re.search(r"\b(?:evening|night|shaam)\b|(?:\b|\d)p\.?m\.?\b", low)
        or any(k in low for k in ("సాయంత్రం", "ఈవినింగ్", "రాత్రి", "शाम"))
    )

    hr: Optional[int] = None
    minute: int = 0
    m_num: Optional[re.Match[str]] = None

    num_matches = [
        m for m in re.finditer(r"(?<!\d)(\d{1,2})(?::(\d{2}))?\s*(?:-\s*)?(am|pm|కి|కు)?(?!\d)", low_for_times)
        if 1 <= int(m.group(1)) <= 23 and int(m.group(2) or 0) <= 59
    ]
    if len(num_matches) >= 2:
        distinct_opts: List[str] = []
        seen_vals: set[Tuple[int, int]] = set()
        for nm in num_matches:
            c_h = int(nm.group(1))
            c_m = int(nm.group(2) or 0)
            key = (c_h if c_h <= 12 else c_h - 12, c_m)
            if key not in seen_vals:
                seen_vals.add(key)
                distinct_opts.append(f"{c_h}:{c_m:02d}" if c_m else f"{c_h}")
        if len(distinct_opts) >= 2:
            if language == "English":
                amb_p = f"Should we schedule for {distinct_opts[0]} or {distinct_opts[1]}{', ' + hon if hon in {'sir', 'madam'} else ''}?"
            elif language == "Hindi":
                amb_p = f"{distinct_opts[0]} बजे या {distinct_opts[1]} बजे {hon}?"
            else:
                amb_p = f"{distinct_opts[0]} ఆ, {distinct_opts[1]} ఆ {hon}, ఏ time కి call చేయమంటారు?"
            return {
                "status": "ambiguous_times",
                "options": distinct_opts[:2],
                "prompt": amb_p,
            }

    if num_matches:
        m_num = num_matches[0]
        cand_hr = int(m_num.group(1))
        cand_min = int(m_num.group(2) or 0)
        raw_suf = (m_num.group(3) or "").lower()
        ampm = raw_suf if raw_suf in {"am", "pm"} else ""
        if 0 <= cand_hr <= 23 and 0 <= cand_min <= 59:
            hr = cand_hr
            minute = cand_min
            if ampm == "pm" and 1 <= hr <= 11:
                hr += 12
            elif ampm == "am" and hr == 12:
                hr = 0
    if hr is None:
        matched_word_hrs: List[int] = []
        for w_tok, w_hr in _TELUGU_HOUR_WORDS.items():
            hit = False
            if w_tok.isascii():
                if re.search(rf"\b{re.escape(w_tok)}\b", low_for_times):
                    hit = True
            elif w_tok in low_for_times:
                hit = True
            if hit and w_hr not in matched_word_hrs:
                matched_word_hrs.append(w_hr)
        if len(matched_word_hrs) >= 2:
            amb_p = f"{matched_word_hrs[0]} ఆ, {matched_word_hrs[1]} ఆ {hon}, ఏ time కి call చేయమంటారు?"
            return {
                "status": "ambiguous_times",
                "options": [str(matched_word_hrs[0]), str(matched_word_hrs[1])],
                "prompt": amb_p,
            }
        if matched_word_hrs:
            hr = matched_word_hrs[0]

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

    # Disambiguate bare 12-hour value using explicit period or DEMO_HOURS (10:00-19:00)
    start_h = int(getattr(settings, "DEMO_START_HOUR", 10))
    end_h = int(getattr(settings, "DEMO_END_HOUR", 19))
    raw_m_suf = (m_num.group(3) or "").lower() if m_num else ""
    if not m_num or raw_m_suf not in {"am", "pm"}:
        if (is_evening or is_afternoon) and 1 <= hr <= 11:
            hr += 12
        elif is_morning:
            if hr == 12:
                hr = 0
        elif 1 <= hr <= 11:
            if start_h <= hr < end_h:
                pass
            elif start_h <= (hr + 12) < end_h:
                hr += 12
            elif 1 <= hr <= 7:
                hr += 12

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
    spoken_time_nat = _format_telugu_natural_time(hr, minute)
    return {
        "status": "valid",
        "hour": hr,
        "minute": minute,
        "time_24h": f"{hr:02d}:{minute:02d}",
        "time_label": time_label,
        "spoken_time_natural": spoken_time_nat,
    }


_TE_HR_WORDS: Dict[int, str] = {
    1: "ఒకటి", 2: "రెండు", 3: "మూడు", 4: "నాలుగు", 5: "ఐదు", 6: "ఆరు",
    7: "ఏడు", 8: "ఎనిమిది", 9: "తొమ్మిది", 10: "పది", 11: "పదకొండు", 12: "పన్నెండు",
}

_TE_HALF_HOUR_WORDS: Dict[int, str] = {
    1: "ఒకటిన్నరకి", 2: "రెండున్నరకి", 3: "మూడున్నరకి", 4: "నాలుగున్నరకి",
    5: "ఐదున్నరకి", 6: "ఆరున్నరకి", 7: "ఏడున్నరకి", 8: "ఎనిమిదిన్నరకి",
    9: "తొమ్మిదిన్నరకి", 10: "పదిన్నరకి", 11: "పదకొండున్నరకి", 12: "పన్నెండున్నరకి",
}

_TE_QUARTER_PAST_WORDS: Dict[int, str] = {
    1: "ఒకటింబావుకి", 2: "రెండుంబావుకి", 3: "మూడుంబావుకి", 4: "నాలుగుంబావుకి",
    5: "ఐదుంబావుకి", 6: "ఆరుంబావుకి", 7: "ఏడుంబావుకి", 8: "ఎనిమిదింబావుకి",
    9: "తొమ్మిదింబావుకి", 10: "పదింబావుకి", 11: "పదకొండుంబావుకి", 12: "పన్నెండుంబావుకి",
}

_TE_UNITS_WORDS: Dict[int, str] = {
    1: "ఒకటి", 2: "రెండు", 3: "మూడు", 4: "నాలుగు", 5: "ఐదు",
    6: "ఆరు", 7: "ఏడు", 8: "ఎనిమిది", 9: "తొమ్మిది", 10: "పది",
    11: "పదకొండు", 12: "పన్నెండు", 13: "పదమూడు", 14: "పద్నాలుగు", 15: "పదిహేను",
    16: "పదహారు", 17: "పదిహేడు", 18: "పద్దెనిమిది", 19: "పందొమ్మిది",
}

_TE_TENS_WORDS: Dict[int, str] = {
    20: "ఇరవై", 30: "ముప్పై", 40: "నలభై", 50: "యాభై",
}


def _telugu_number_word(n: int) -> str:
    if n in _TE_UNITS_WORDS:
        return _TE_UNITS_WORDS[n]
    tens = (n // 10) * 10
    rem = n % 10
    tens_w = _TE_TENS_WORDS.get(tens, str(tens))
    if rem == 0:
        return tens_w
    return f"{tens_w} {_TE_UNITS_WORDS.get(rem, str(rem))}"


def _format_telugu_natural_time(hr: int, minute: int) -> str:
    """Format IST hour & minute in 100% natural spoken Telugu (no English numbers/AM/PM)."""
    disp_h = hr - 12 if hr > 12 else (12 if hr == 0 else hr)
    if hr < 12:
        period_te = "పొద్దున"
    elif hr < 16:
        period_te = "మధ్యాహ్నం"
    elif hr < 20:
        period_te = "సాయంత్రం"
    else:
        period_te = "రాత్రి"
    h_word = _TE_HR_WORDS.get(disp_h, str(disp_h))
    if minute == 0:
        return f"{period_te} {h_word} గంటలకి"
    if minute == 30:
        return f"{period_te} {_TE_HALF_HOUR_WORDS.get(disp_h, h_word + 'న్నరకి')}"
    if minute == 15:
        return f"{period_te} {_TE_QUARTER_PAST_WORDS.get(disp_h, h_word + 'ంబావుకి')}"
    if minute == 45:
        next_disp = 1 if disp_h == 12 else (disp_h + 1)
        next_hr24 = (hr + 1) % 24
        if next_hr24 < 12:
            q_period = "పొద్దున"
        elif next_hr24 < 16:
            q_period = "మధ్యాహ్నం"
        elif next_hr24 < 20:
            q_period = "సాయంత్రం"
        else:
            q_period = "రాత్రి"
        next_word = _TE_HR_WORDS.get(next_disp, str(next_disp))
        return f"{q_period} {next_word}కి పావు తక్కువ"
    min_word = _telugu_number_word(minute)
    return f"{period_te} {h_word} {min_word}కి"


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
    clean = (text or "").strip()
    if not clean:
        return None
    if not re.search(
        r"(?:నా\s*పేరు|మంచి\s*పేరు|పేరు|my\s+name\s+is|this\s+is|i\s+am|i'm|call\s+me|నేను|ఇది|కాదు|मेरा\s+नाम)",
        clean,
        re.IGNORECASE,
    ):
        return None
    return extract_clean_customer_name_from_utterance(clean)


_GLOBAL_DEMO_PROMPT_COUNTER = 0


def _pick_natural_demo_variant(pool: List[str], call_memory: Dict[str, Any]) -> str:
    global _GLOBAL_DEMO_PROMPT_COUNTER
    _GLOBAL_DEMO_PROMPT_COUNTER += 1
    used_qs = {str(x).strip().lower() for x in (call_memory.get("used_questions") or []) if x}
    unused = [p for p in pool if p.strip().lower() not in used_qs]
    candidates = unused or pool
    idx = (_GLOBAL_DEMO_PROMPT_COUNTER - 1) % len(candidates)
    return candidates[idx]


_EN_TO_TE_WEEKDAY: Dict[str, str] = {
    "Monday": "సోమవారం",
    "Tuesday": "మంగళవారం",
    "Wednesday": "బుధవారం",
    "Thursday": "గురువారం",
    "Friday": "శుక్రవారం",
    "Saturday": "శనివారం",
    "Sunday": "ఆదివారం",
}


def _te_time_loc(spoken_t: str) -> str:
    s = (spoken_t or "").strip()
    if not s:
        return ""
    return s if (s.endswith(("కి", "కు", "తక్కువ")) or "పావు తక్కువ" in s) else f"{s} కి"


def _booked_goodbye_day_phrase(booking: Optional[Dict[str, Any]]) -> str:
    """Return spoken Telugu day/time goodbye prefix matching the booked demo slot."""
    b = booking or {}
    if b.get("is_tomorrow"):
        return "రేపు "
    if b.get("is_today"):
        st = str(b.get("spoken_time_natural") or "")
        if "పొద్దున" in st or "ఉదయం" in st:
            return "పొద్దున "
        if "మధ్యాహ్నం" in st:
            return "మధ్యాహ్నం "
        if "రాత్రి" in st:
            return "రాత్రి "
        return "సాయంత్రం "
    wd_te = b.get("weekday_te") or _EN_TO_TE_WEEKDAY.get(str(b.get("weekday") or ""), "")
    if not wd_te:
        sd = str(b.get("spoken_day_date") or "")
        for te_name in _EN_TO_TE_WEEKDAY.values():
            if te_name in sd:
                wd_te = te_name
                break
    return f"{wd_te} " if wd_te else "అప్పుడు "


def _get_demo_booking_step_prompt(
    demo_state: str,
    *,
    hon: str,
    booking: Dict[str, Any],
    call_memory: Dict[str, Any],
    customer_name: Optional[str] = None,
    language: str = "Telugu",
) -> str:
    biz = _format_business_slot(call_memory.get("business_type"))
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
    c_state_b = (call_memory or {}).get("call_state") or {}
    prof_b = (call_memory or {}).get("customer_profile") or {}
    is_purchase_call = (
        c_state_b.get("purchase_intent") == "ready_to_buy"
        or (call_memory or {}).get("purchase_intent") == "ready_to_buy"
        or prof_b.get("purchase_intent") == "ready_to_buy"
    )

    if demo_state == "step_day":
        if is_purchase_call:
            if language == "English":
                return _pick_natural_demo_variant(
                    [f"When are you free{en_tail}? I will call you personally for setup and payment then."],
                    call_memory,
                )
            if language == "Hindi":
                return _pick_natural_demo_variant(
                    [f"आप किस time पर free रहेंगे {hi_hon}? तब मैं ही setup और payment के लिए call कर लूंगा।"],
                    call_memory,
                )
            return _pick_natural_demo_variant(
                [f"మీరు ఏ time కి free గా ఉంటారు {hon}? Setup, payment కోసం నేనే call చేసి help చేస్తా."],
                call_memory,
            )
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
                    f"आप किस time पर free रहेंगे {hi_hon}? तब मैं ही call करके demo दिखा दूँगी।",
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
        rel_day = _booked_goodbye_day_phrase(booking)
        if is_purchase_call:
            if language == "English":
                return f"Okay {disp_name}, I will personally call you on {spoken_d} at {booking.get('time_label', '')} to help with setup and payment. Thank you{en_tail}, talk to you then!"
            if language == "Hindi":
                return f"ठीक है {disp_name}, {spoken_d} {spoken_t} setup और payment के लिए मैं ही call करके help करूँगी। Thank you {hi_hon}, फिर बात करते हैं!"
            return f"సరే {name_part}, {spoken_d} {_te_time_loc(spoken_t)} setup, payment కోసం నేనే call చేసి help చేస్తా. Thank you {hon}, {rel_day}మాట్లాడదాం!"
        if language == "English":
            return f"Okay {disp_name}, I will personally call you on {spoken_d} at {booking.get('time_label', '')} and show the demo. Thank you{en_tail}, talk to you then!"
        if language == "Hindi":
            return f"ठीक है {disp_name}, {spoken_d} {spoken_t} मैं ही call करके demo दिखा दूँगी। Thank you {hi_hon}, फिर बात करते हैं!"
        return f"సరే {name_part}, {spoken_d} {_te_time_loc(spoken_t)} నేనే call చేసి demo చూపిస్తా. Thank you {hon}, {rel_day}మాట్లాడదాం!"
    return ""


def _extract_bare_or_phrased_name(text: str) -> Optional[str]:
    return extract_clean_customer_name_from_utterance(text)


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
        and demo_status in {"not_offered", "offered", "accepted"}
        and _is_buying_signal(clean, call_state=call_state)
    )

    if is_buying_signal:
        plan_key = _extract_plan_interest(clean, call_state.get("plan_interest")) or "pro"
        plan_disp = {"pro": "Pro plan", "advance": "Advance plan", "international": "International plan"}[plan_key]
        plan_crm = {"pro": "Pro Plan", "advance": "Advance Plan", "international": "International Plan"}[plan_key]
        call_state["plan_interest"] = plan_key
        call_state["purchase_intent"] = "ready_to_buy"
        call_memory["purchase_intent"] = "ready_to_buy"
        call_memory.setdefault("customer_profile", {})["purchase_intent"] = "ready_to_buy"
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
            if time_inline.get("status") == "ambiguous_times":
                call_memory["demo_state"] = "step_exact_time"
                sync_call_state(call_memory)
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                    "reply": time_inline["prompt"],
                    "call_ended": False,
                }
            if time_inline.get("status") == "valid":
                booking["time_label"] = time_inline["time_label"]
                booking["time_24h"] = time_inline["time_24h"]
                booking["spoken_time_natural"] = time_inline["spoken_time_natural"]
                call_memory["demo_state"] = "booked" if (booking.get("name") or call_memory.get("phone_confirmed")) else "step_ask_name"
                sync_call_state(call_memory)
                spoken_d_short = (
                    "రేపు"
                    if booking.get("is_tomorrow")
                    else ("ఈరోజు" if booking.get("is_today") else day_inline["spoken_day_date"])
                )
                if language == "English":
                    reply_txt = f"Alright {hon}, with the {plan_disp}, I will personally call you on {spoken_d_short} at {booking['time_label']} for setup."
                elif language == "Hindi":
                    reply_txt = f"ठीक है {hon}, {plan_disp} के साथ {spoken_d_short} {time_inline['spoken_time_natural']} मैं ही setup के लिए call करूँगी।"
                else:
                    reply_txt = f"సరే {hon}, {plan_disp} తో {spoken_d_short} {_te_time_loc(time_inline['spoken_time_natural'])} నేనే call చేసి setup చూపిస్తా."
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "BUYING_SIGNAL_READY",
                    "reply": reply_txt,
                    "call_ended": False,
                    "crm_patch": {
                        "recommended_plan": plan_crm,
                        "callback_preferred_time": f"{day_inline['spoken_day_date']} {time_inline['spoken_time_natural']}".strip(),
                        "lead_status": "Hot",
                        "follow_up_status": "Interested",
                    },
                }
        sync_call_state(call_memory)
        if language == "English":
            buy_reply = f"Great! Let us get started with the {plan_disp}. I will personally call you for setup and payment details. What time works best?"
        elif language == "Hindi":
            buy_reply = f"बहुत बढ़िया {hon}! {plan_disp} से start करते हैं। Setup और payment details के लिए मैं खुद call करके help करूँगी। आपको कौन सा time ठीक रहेगा?"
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
        rel_day = _booked_goodbye_day_phrase(booking)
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

    if demo_state == "declined":
        return None
    if demo_state == "idle" and demo_status == "not_offered" and int(call_memory.get("stage", 6)) < 6 and not _DEMO_EXPLICIT_ASK_RE.search(clean):
        return None

    def _next_after_time(prefix_ack: str = "") -> Dict[str, Any]:
        if not booking.get("date"):
            call_memory["demo_state"] = "step_day"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "reply": (prefix_ack + " " if prefix_ack else "") + _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, customer_name=customer_name, language=language),
                "call_ended": False,
            }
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

        day_res_idle = resolve_demo_day_ist(clean, now_ist=now_ist) if not has_question and not _BOOKING_NO_RE.search(clean) else {"status": "unrecognized"}
        time_res_idle = resolve_demo_time_ist(
            clean,
            target_date=day_res_idle.get("date") if day_res_idle.get("status") == "valid" else None,
            now_ist=now_ist,
            honorific=hon,
            language=language,
        ) if not has_question and not _BOOKING_NO_RE.search(clean) else {"status": "unrecognized"}
        has_inline_slot_idle = (
            int(call_memory.get("stage", 6)) >= 6
            and (
                (day_res_idle.get("status") == "valid" and time_res_idle.get("status") in {"valid", "ambiguous_times", "outside_hours", "past_today", "vague"})
                or time_res_idle.get("status") in {"valid", "ambiguous_times", "outside_hours", "past_today"}
            )
        )

        if explicit_demo or has_inline_slot_idle:
            call_memory["demo_offered"] = True
            call_state["demo_status"] = "accepted"
            if day_res_idle.get("status") == "valid":
                booking["date"] = day_res_idle["date"]
                booking["iso_date"] = day_res_idle["iso_date"]
                booking["weekday"] = day_res_idle["weekday"]
                booking["date_label"] = day_res_idle["date_label"]
                booking["spoken_day_date"] = day_res_idle["spoken_day_date"]
                booking["is_today"] = bool(day_res_idle.get("is_today"))
                booking["is_tomorrow"] = bool(day_res_idle.get("is_tomorrow"))
                if time_res_idle.get("status") == "ambiguous_times":
                    booking["exact_time_prompt"] = time_res_idle["prompt"]
                    call_memory["demo_state"] = "step_exact_time"
                    sync_call_state(call_memory)
                    return {
                        "mode": "scripted",
                        "stage": 7,
                        "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                        "reply": time_res_idle["prompt"],
                        "call_ended": False,
                    }
                if time_res_idle.get("status") in {"outside_hours", "past_today", "vague"}:
                    prompt_err = time_res_idle.get("nearest_prompt") or time_res_idle.get("prompt_suffix") or ""
                    booking["exact_time_prompt"] = prompt_err
                    call_memory["demo_state"] = "step_exact_time"
                    sync_call_state(call_memory)
                    lbl_map = {
                        "outside_hours": "DEMO_STEP_3_OUTSIDE_HOURS",
                        "past_today": "DEMO_STEP_3_PAST_TODAY",
                        "vague": "DEMO_STEP_3_EXACT_TIME",
                    }
                    return {
                        "mode": "scripted",
                        "stage": 7,
                        "stage_label": lbl_map.get(time_res_idle["status"], "DEMO_STEP_3_EXACT_TIME"),
                        "reply": prompt_err,
                        "call_ended": False,
                    }
                if time_res_idle.get("status") == "valid":
                    booking["time_label"] = time_res_idle["time_label"]
                    booking["time_24h"] = time_res_idle["time_24h"]
                    booking["spoken_time_natural"] = time_res_idle["spoken_time_natural"]
                    return _next_after_time(f"సరే {hon}, {day_res_idle['spoken_day_date']} {_te_time_loc(time_res_idle['spoken_time_natural'])} నోట్ చేసుకున్నాను.")
                if booking.get("time_24h"):
                    return _next_after_time()
                call_memory["demo_state"] = "step_time"
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_2_TIME",
                    "reply": _get_demo_booking_step_prompt("step_time", hon=hon, booking=booking, call_memory=call_memory, language=language),
                    "call_ended": False,
                }
            if time_res_idle.get("status") == "ambiguous_times":
                booking["exact_time_prompt"] = time_res_idle["prompt"]
                call_memory["demo_state"] = "step_exact_time"
                sync_call_state(call_memory)
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                    "reply": time_res_idle["prompt"],
                    "call_ended": False,
                }
            if time_res_idle.get("status") in {"outside_hours", "past_today"}:
                booking["exact_time_prompt"] = time_res_idle["nearest_prompt"]
                call_memory["demo_state"] = "step_exact_time"
                sync_call_state(call_memory)
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_3_OUTSIDE_HOURS" if time_res_idle["status"] == "outside_hours" else "DEMO_STEP_3_PAST_TODAY",
                    "reply": time_res_idle["nearest_prompt"],
                    "call_ended": False,
                }
            if time_res_idle.get("status") == "valid":
                booking["time_label"] = time_res_idle["time_label"]
                booking["time_24h"] = time_res_idle["time_24h"]
                booking["spoken_time_natural"] = time_res_idle["spoken_time_natural"]
                return _next_after_time(f"సరే {hon}, {_te_time_loc(time_res_idle['spoken_time_natural'])} నోట్ చేసుకున్నాను.")
            call_memory["demo_state"] = "step_day"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "reply": "తప్పకుండా! " + _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }

        prof_check = get_or_init_customer_profile(call_memory)
        discovery_ready_for_demo = bool(
            prof_check.get("business_type")
            and str(prof_check.get("has_website") or "").lower() in {"yes", "no"}
        )
        if not call_memory.get("demo_offered") and discovery_ready_for_demo and features_done and interest_expr:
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
        _explicit_accept_in_offer = bool(
            re.search(
                r"(?:ఆ\s+చేయండి|అవును\s+చేయండి|చేయండి|చెయ్యండి|arrange\s*(?:చేయ|chey|kar|it)|చూస్తా|చూద్దాం|చూపిం|book\s*(?:చేయ|it)|schedule\s*(?:చేయ|it))",
                clean,
                re.IGNORECASE,
            )
        )
        if has_question:
            if _explicit_accept_in_offer and not _BOOKING_NO_RE.search(clean):
                # Customer clearly accepted demo AND asked a question (e.g. "ఆ చేయండి Sir కానీ... price ఎంత sir?")
                call_memory["demo_offered"] = True
                call_state["demo_status"] = "accepted"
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
                    sync_call_state(call_memory)
                    return {
                        "mode": "early_question",
                        "stage": 7,
                        "stage_label": "DEMO_ACCEPTED_ASK_TIME_FIRST",
                        "return_question": _get_demo_booking_step_prompt("step_time", hon=hon, booking=booking, call_memory=call_memory, language=language),
                    }
                call_memory["demo_state"] = "step_day"
                sync_call_state(call_memory)
                _hi_hon = hon if hon in {"sir", "madam"} else "जी"
                _en_tail = f", {hon}" if hon in {"sir", "madam"} else ""
                return {
                    "mode": "early_question",
                    "stage": 7,
                    "stage_label": "DEMO_ACCEPTED_ASK_TIME_FIRST",
                    "return_question": (
                        f"Demo కి మీకు ఏ రోజు, ఏ time convenient గా ఉంటుంది {hon}?"
                        if language == "Telugu"
                        else (
                            f"Demo के लिए कौन सा दिन और time ठीक रहेगा {_hi_hon}?"
                            if language == "Hindi"
                            else f"What day and time works best for your demo{_en_tail}?"
                        )
                    ),
                }
            # Bare unclear question ("Okay, features ఏంటి?"): do NOT count as agreement; answer FIRST!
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
            if time_inline.get("status") == "ambiguous_times":
                booking["exact_time_prompt"] = time_inline["prompt"]
                call_memory["demo_state"] = "step_exact_time"
                sync_call_state(call_memory)
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                    "reply": time_inline["prompt"],
                    "call_ended": False,
                }
            if time_inline.get("status") in {"outside_hours", "past_today", "vague"}:
                prompt_err = time_inline.get("nearest_prompt") or time_inline.get("prompt_suffix") or ""
                booking["exact_time_prompt"] = prompt_err
                call_memory["demo_state"] = "step_exact_time"
                sync_call_state(call_memory)
                lbl_map = {
                    "outside_hours": "DEMO_STEP_3_OUTSIDE_HOURS",
                    "past_today": "DEMO_STEP_3_PAST_TODAY",
                    "vague": "DEMO_STEP_3_EXACT_TIME",
                }
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": lbl_map.get(time_inline["status"], "DEMO_STEP_3_EXACT_TIME"),
                    "reply": prompt_err,
                    "call_ended": False,
                }
            if time_inline.get("status") == "valid":
                booking["time_label"] = time_inline["time_label"]
                booking["time_24h"] = time_inline["time_24h"]
                booking["spoken_time_natural"] = time_inline["spoken_time_natural"]
                return _next_after_time(f"సరే {hon}, {day_inline['spoken_day_date']} {_te_time_loc(time_inline['spoken_time_natural'])} నోట్ చేసుకున్నాను.")
            if booking.get("time_24h"):
                return _next_after_time()
            call_memory["demo_state"] = "step_time"
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_2_TIME",
                "reply": _get_demo_booking_step_prompt("step_time", hon=hon, booking=booking, call_memory=call_memory, language=language),
                "call_ended": False,
            }
        time_inline_only = resolve_demo_time_ist(clean, target_date=None, now_ist=now_ist, honorific=hon, language=language)
        if time_inline_only.get("status") == "ambiguous_times":
            booking["exact_time_prompt"] = time_inline_only["prompt"]
            call_memory["demo_state"] = "step_exact_time"
            sync_call_state(call_memory)
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                "reply": time_inline_only["prompt"],
                "call_ended": False,
            }
        if time_inline_only.get("status") in {"outside_hours", "past_today"}:
            booking["exact_time_prompt"] = time_inline_only["nearest_prompt"]
            call_memory["demo_state"] = "step_exact_time"
            sync_call_state(call_memory)
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_OUTSIDE_HOURS" if time_inline_only["status"] == "outside_hours" else "DEMO_STEP_3_PAST_TODAY",
                "reply": time_inline_only["nearest_prompt"],
                "call_ended": False,
            }
        if time_inline_only.get("status") == "valid":
            booking["time_label"] = time_inline_only["time_label"]
            booking["time_24h"] = time_inline_only["time_24h"]
            booking["spoken_time_natural"] = time_inline_only["spoken_time_natural"]
            return _next_after_time(f"సరే {hon}, {_te_time_loc(time_inline_only['spoken_time_natural'])} నోట్ చేసుకున్నాను.")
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
            used_s = {s.lower() for s in (call_memory.get("used_sentences") or [])}
            ret_q = _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language)
            if any(sent.lower() in used_s for sent in re.split(r"(?<=[.!?।])\s+", ret_q) if sent.strip()):
                ret_q = f"ఇంతకీ ఏ time కి free గా ఉంటారు {hon}?" if language == "Telugu" else ret_q
            return {
                "mode": "early_question",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "return_question": ret_q,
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
            if time_res.get("status") == "ambiguous_times":
                call_memory["demo_state"] = "step_exact_time"
                sync_call_state(call_memory)
                return {
                    "mode": "scripted",
                    "stage": 7,
                    "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                    "reply": time_res["prompt"],
                    "call_ended": False,
                }
            if time_res.get("status") == "valid":
                booking["time_label"] = time_res["time_label"]
                booking["time_24h"] = time_res["time_24h"]
                booking["spoken_time_natural"] = time_res["spoken_time_natural"]
                sync_call_state(call_memory)
                return _next_after_time(f"సరే {hon}, {day_res['spoken_day_date']} {_te_time_loc(time_res['spoken_time_natural'])} నోట్ చేసుకున్నాను.")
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
        if time_only.get("status") == "ambiguous_times":
            call_memory["demo_state"] = "step_exact_time"
            sync_call_state(call_memory)
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                "reply": time_only["prompt"],
                "call_ended": False,
            }
        if time_only.get("status") == "valid":
            booking["time_label"] = time_only["time_label"]
            booking["time_24h"] = time_only["time_24h"]
            booking["spoken_time_natural"] = time_only["spoken_time_natural"]
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_1_DAY",
                "reply": f"సరే {hon}, {_te_time_loc(time_only['spoken_time_natural'])} నోట్ చేసుకున్నాను. ఏ రోజు call చేయమంటారు?",
                "call_ended": False,
            }
        prev_sents = {s.lower() for s in (call_memory.get("used_sentences") or [])}
        if booking.get("time_24h"):
            sp_t_keep = _te_time_loc(booking.get("spoken_time_natural") or booking.get("time_label") or "")
            if language == "English":
                step_day_p = f"Sorry{', ' + hon if hon in {'sir', 'madam'} else ''}, which day did you say? Today or tomorrow?"
            else:
                day_cands = [
                    f"Sorry {hon}, ఏ రోజు అన్నారు? ఈరోజా, రేపా?",
                    f"{sp_t_keep} నోట్ చేసుకున్నాను. ఏ రోజు call చేయమంటారు {hon}?" if sp_t_keep else f"ఏ రోజు call చేయమంటారు {hon}?",
                ]
                step_day_p = next((dc for dc in day_cands if dc.lower() not in prev_sents), day_cands[0])
        else:
            step_day_p = _get_demo_booking_step_prompt("step_day", hon=hon, booking=booking, call_memory=call_memory, language=language)
            if any(s.lower() in prev_sents for s in re.split(r"(?<=[.!?।])\s+", step_day_p) if s.strip()):
                step_day_p = f"Sorry {hon}, ఏ రోజు అన్నారు? ఈరోజా, రేపా?" if language == "Telugu" else f"Sorry {hon}, which day works for you?"
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_1_DAY",
            "reply": step_day_p,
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
        if time_res.get("status") == "ambiguous_times":
            booking["exact_time_prompt"] = time_res["prompt"]
            call_memory["demo_state"] = "step_exact_time"
            sync_call_state(call_memory)
            return {
                "mode": "scripted",
                "stage": 7,
                "stage_label": "DEMO_STEP_3_AMBIGUOUS_TIME",
                "reply": time_res["prompt"],
                "call_ended": False,
            }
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
        if booking.get("time_24h") and time_res.get("status") == "unrecognized":
            if new_day.get("status") == "valid" and new_day.get("is_today"):
                now_t = _get_ist_now(now_ist).time()
                bh, bm = [int(x) for x in str(booking["time_24h"]).split(":")[:2]]
                if dt_time(bh, bm) <= now_t:
                    booking.pop("time_24h", None)
                    booking.pop("time_label", None)
                    booking.pop("spoken_time_natural", None)
                    past_msg = f"ఆ time దాటింది {hon}. ఈరోజు ఇంకేదైనా time చూద్దామా, లేక ఇంకో రోజు పెట్టుకుందామా?"
                    booking["exact_time_prompt"] = past_msg
                    call_memory["demo_state"] = "step_exact_time"
                    return {
                        "mode": "scripted",
                        "stage": 7,
                        "stage_label": "DEMO_STEP_3_PAST_TODAY",
                        "reply": past_msg,
                        "call_ended": False,
                    }
            return _next_after_time()
        prev_sents = {s.lower() for s in (call_memory.get("used_sentences") or [])}
        unclear_p = f"దాదాపు ఎన్ని గంటలకు free గా ఉంటారు {hon}? Morning ten నుంచి evening seven మధ్యలో ఎప్పుడైనా ok."
        if unclear_p.lower() in prev_sents or any("గంటలకు" in ps or "free గా ఉంటారు" in ps for ps in prev_sents):
            unclear_p = f"Sorry {hon}, ఏ time అన్నారు?"
        return {
            "mode": "scripted",
            "stage": 7,
            "stage_label": "DEMO_STEP_3_EXACT_TIME",
            "reply": unclear_p,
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
        rel_day = _booked_goodbye_day_phrase(booking)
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
    convert_all_digits: bool = True,
) -> str:
    """Enforce mode-specific sentence count, word budget, and <=15s audio limit before TTS playback."""
    clean = _sanitize_voice_text_rules(text, honorific=honorific, language=language, convert_all_digits=convert_all_digits)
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


NO_WEBSITE_PITCH_VARIANTS_TE: Tuple[str, ...] = (
    "అలాగా, పర్లేదు! MyShopzzy లో మీ website కొన్ని నిమిషాల్లోనే ready అవుతుంది, డబ్బు నేరుగా మీ bank account కే వస్తుంది, commission ఉండదు. మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు?",
    "అర్థమైంది, పర్లేదు. మన MyShopzzy లో కొన్ని నిమిషాల్లోనే మీ online store ready చేసుకోవచ్చు, customer pay చేసే డబ్బు నేరుగా మీ bank account కే వస్తుంది, మేము commission తీసుకోము. ఇప్పుడు customers ఎక్కువగా WhatsApp లో order చేస్తున్నారా, లేక shop కే వస్తున్నారా?",
    "అయితే చాలా మంచి time లో మాట్లాడాం! MyShopzzy లో మీ website కొన్ని నిమిషాల్లోనే ready అవుతుంది, customers pay చేసిన డబ్బు straight మీ bank account కే వస్తుంది, zero commission. ప్రస్తుతానికి orders ఎక్కడి నుంచి వస్తున్నాయి?",
    "సరే, tension లేదు. MyShopzzy లో website కొన్ని నిమిషాల్లోనే ready అయిపోతుంది, వచ్చిన ప్రతీ payment నేరుగా మీ bank account కే వస్తుంది, ఎలాంటి commission ఉండదు. ఇప్పుడు daily orders ఎలా handle చేస్తున్నారు?",
    "పర్లేదు! MyShopzzy లో మీ business కి కొన్ని నిమిషాల్లోనే website ready అవుతుంది, customers online లో pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది, మేము commission తీసుకోము. మరి ఇప్పటిదాకా orders ఎలా తీసుకుంటున్నారు?",
)

_PURE_NO_WEBSITE_NEG_RE = re.compile(
    r"(?:\bno\s+website\b|\bdon'?t\s+have\s+(?:a\s+)?website\b|website\s+ఏమీ\s*లేద|website\s+లేద|వెబ్‌?సైట్\s+లేద|లేదమ్మా|లేదండి|ఏమీ\s+లేద)",
    re.IGNORECASE,
)
_EXTRA_TOPIC_WITH_NO_WEB_RE = re.compile(
    r"(?:\binstagram\b|\binsta\b|ఇన్‌స్టా|\bwhatsapp\b|వాట్సాప్|\boffline\b|\bshop\s+కూడా\b|దుకాణం|షాపు|షాప్|\border\w*\b|ఆర్డర్|\bprice\b|\bcost\b|\bfeature\w*\b|\bdifference\b|\bdemo\b|\bproblem\b|\bdoubt\b|\d+)",
    re.IGNORECASE,
)


def _maybe_pick_cached_no_website_variant(
    *,
    profile_obj: Optional[Dict[str, Any]],
    prev_has_website: Optional[str],
    call_memory: Optional[Dict[str, Any]],
    clean_query: str,
    prev_last_q: str,
    effective_language: str,
    route: str,
    early_return_question: Optional[str],
    stage_call_ended: bool,
) -> Optional[str]:
    """Pick a non-repeating pre-generated no-website pitch variant (<1s cached audio) when customer purely says no website."""
    if (
        call_memory is None
        or effective_language != "Telugu"
        or bool(call_memory.get("no_website_pitched"))
        or str(prev_has_website or "").lower() in {"yes", "no"}
        or early_return_question is not None
        or stage_call_ended
        or "?" in (clean_query or "")
        or _KB_INQUIRY_CUE_RE.search(clean_query or "")
        or route in {"ai_identity", "human_transfer", "polite_decline", "polite_busy", "unknown_company_info", "company_specific", "follow_up_company", "mixed"}
    ):
        return None
    q_clean = (clean_query or "").strip()
    if len(q_clean.split()) > 6:
        return None
    if _EXTRA_TOPIC_WITH_NO_WEB_RE.search(q_clean):
        return None

    has_site_now = str((profile_obj or {}).get("has_website") or "").lower() == "no"
    in_neg_phrase = bool(_PURE_NO_WEBSITE_NEG_RE.search(q_clean))
    asked_website_prev = (
        str(call_memory.get("last_goal_label") or "") == "GOAL_DISCOVER_WEBSITE"
        or "website" in (prev_last_q or "").lower()
    )
    short_plain_no = q_clean.lower().strip(" .,!?।") in {"లేదు", "లేదండి", "లేదమ్మా", "no", "nope"} and asked_website_prev
    if not (has_site_now or in_neg_phrase or short_plain_no):
        return None

    claims_now = load_sales_claims()
    if not (
        bool((claims_now.get("instant_website") or {}).get("confirmed", True))
        and bool((claims_now.get("no_commission") or {}).get("confirmed", True))
    ):
        return None

    used = set(call_memory.get("used_no_website_variants") or [])
    candidates = [v for v in NO_WEBSITE_PITCH_VARIANTS_TE if v not in used] or list(NO_WEBSITE_PITCH_VARIANTS_TE)
    chosen = random.choice(candidates)
    call_memory.setdefault("used_no_website_variants", []).append(chosen)
    if profile_obj is not None:
        profile_obj["has_website"] = "no"
    call_memory["no_website_pitched"] = True
    call_memory["step5_pitched"] = True
    call_memory["orders_question_asked"] = True
    call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
    return chosen


_EN_CONCERN_CLICHE_RE = re.compile(
    r"^\s*I\s+(?:completely\s+|totally\s+|really\s+|fully\s+)?understand\s+your\s+(?:concern|point|doubt|worry)(?:\s+(?:about|regarding|with)\s+[^,.!?;]+)?(?:\s*,\s*(?:but|and)?|\s+(?:but|and)\b|\s*[.!]\s*)",
    re.IGNORECASE,
)
_EN_HAPPY_TO_RE = re.compile(
    r"\b(?:I'd|I\s+would|I'm|I\s+am)\s+(?:be\s+)?(?:more\s+than\s+|really\s+)?happy\s+to\s+",
    re.IGNORECASE,
)


def _strip_english_call_centre_cliches(text: str) -> str:
    """Strip stiff call-centre filler clichés from English replies while keeping concrete facts."""
    s = (text or "").strip()
    if not s:
        return ""
    if _EN_CONCERN_CLICHE_RE.match(s):
        rest = _EN_CONCERN_CLICHE_RE.sub("", s, count=1).strip()
        if rest:
            rest = rest[0].upper() + rest[1:]
            s = f"Fair point. {rest}"
        else:
            s = "Fair point."
    s = _EN_HAPPY_TO_RE.sub("I can ", s)
    s = re.sub(r"\bCertainly,\s*", "", s, flags=re.IGNORECASE)
    return " ".join(s.split()).strip()


def _maybe_build_no_website_pitch(
    *,
    profile_obj: Optional[Dict[str, Any]],
    discovery: Dict[str, Any],
    call_memory: Dict[str, Any],
    clean_query: str,
    route: str,
) -> Optional[str]:
    """Return consistent no-website pitch with both confirmed claims when applicable."""
    if (
        (profile_obj or {}).get("has_website") != "no"
        or call_memory.get("no_website_pitched")
        or "?" in clean_query
        or _KB_INQUIRY_CUE_RE.search(clean_query)
        or route in {"ai_identity", "human_transfer", "polite_decline", "polite_busy"}
    ):
        return None
    claims_now = load_sales_claims()
    if not (
        bool((claims_now.get("instant_website") or {}).get("confirmed", True))
        and bool((claims_now.get("no_commission") or {}).get("confirmed", True))
    ):
        return None
    call_memory["no_website_pitched"] = True
    call_memory["step5_pitched"] = True
    call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
    hon_nw = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
    biz_disp = _format_business_slot((profile_obj or {}).get("business_type"))
    loc_nw = (profile_obj or {}).get("location")
    opener_nw = (
        f"ఓ, {loc_nw} లో {biz_disp} ఆ, super!"
        if loc_nw
        else "అలాగా!"
    )
    chs_nw = [str(c).lower() for c in ((profile_obj or {}).get("sales_channels") or [])]
    has_offline_nw = bool(
        (profile_obj or {}).get("has_physical_shop")
        or (profile_obj or {}).get("needs_pos")
        or "shop" in chs_nw
    )
    if has_offline_nw:
        call_memory["offline_shop_explained"] = True
        q_low_nw = (clean_query or "").lower()
        explicit_offline = any(
            tok in q_low_nw for tok in ("offline", "shop కూడా ఉంది", "దుకాణం ఉంది", "షాపు ఉంది", "షాప్ ఉంది")
        )
        stock_sent = (
            " Shop లో అమ్మినా, online లో అమ్మినా ఏ item ఎంత stock ఉందో ఒకే చోట కనిపిస్తుంది."
            if explicit_offline
            else ""
        )
        offline_bill_line = (
            " మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు."
            + stock_sent
        )
    else:
        offline_bill_line = ""
    if not chs_nw:
        tail_nw = " మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు?"
    elif "whatsapp" in chs_nw and "jewel" not in biz_disp and not has_offline_nw:
        tail_nw = " మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు."
    else:
        tail_nw = ""
    return (
        f"{opener_nw} MyShopzzy లో మీ {biz_disp} కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది. "
        f"{_money_no_commission_line(hon_nw)}"
        + offline_bill_line
        + tail_nw
    )


def _maybe_build_offline_shop_reply(
    *,
    profile_obj: Optional[Dict[str, Any]],
    discovery: Dict[str, Any],
    call_memory: Dict[str, Any],
    clean_query: str,
    language: str,
    route: str,
) -> Optional[str]:
    """Explain offline counter billing + unified online/shop stock tracking once when caller mentions an offline shop."""
    if (
        not profile_obj
        or not profile_obj.get("has_physical_shop")
        or call_memory.get("offline_shop_explained")
        or str(profile_obj.get("has_website") or "unknown").lower() not in {"yes", "no"}
        or "?" in clean_query
        or _KB_INQUIRY_CUE_RE.search(clean_query)
        or route in {"ai_identity", "human_transfer", "polite_decline", "polite_busy"}
    ):
        return None
    call_memory["offline_shop_explained"] = True
    call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
    hon_off = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
    en_h = f", {hon_off}" if hon_off in {"sir", "madam"} else ""
    biz_disp = _format_business_slot(profile_obj.get("business_type"))
    orders_missing = not (profile_obj.get("orders_per_day") or profile_obj.get("product_count")) and "volume" not in (call_memory.get("asked_topics") or [])
    if orders_missing:
        call_memory.setdefault("asked_topics", []).append("volume")

    chs_low_off = [str(c).lower() for c in ((profile_obj or {}).get("sales_channels") or [])]
    extra_chs_labels: List[str] = []
    if str((profile_obj or {}).get("has_website") or "").lower() == "yes" or "website" in clean_query.lower() or "వెబ్" in clean_query.lower():
        if "website" not in extra_chs_labels:
            extra_chs_labels.append("website")
    extra_chs_labels.append("offline shop")
    if any("whatsapp" in c for c in chs_low_off) or "whatsapp" in clean_query.lower():
        extra_chs_labels.append("WhatsApp")
    if any("instagram" in c for c in chs_low_off) or "instagram" in clean_query.lower() or "insta" in clean_query.lower():
        extra_chs_labels.append("Instagram")
    multi_chs_text = ", ".join(extra_chs_labels)
    if language == "English":
        base_off = (
            f"For walk-in customers at your {biz_disp} shop too, you can generate bills right inside this same app{en_h}. "
            "Whether you sell in your shop or online, you can see exact stock for every item in one place."
        )
        if len(extra_chs_labels) >= 2:
            base_off = f"Got it, managing {multi_chs_text} together keeps you busy. {base_off}"
        tail_off = f" Roughly how many daily orders do you get{en_h}?" if orders_missing else ""
        return collapse_double_reactions_and_honorifics((base_off + tail_off).strip(), max_honorifics=1)

    if language == "Hindi":
        hi_h = hon_off if hon_off in {"sir", "madam"} else "जी"
        base_off = (
            f"आपकी {biz_disp} दुकान पर आने वाले customers का bill भी इसी app में बना सकते हैं {hi_h}। "
            "दुकान में बेचें या online, किस item का कितना stock बचा है सब एक जगह दिखता है।"
        )
        tail_off = " रोज़ लगभग कितने orders आ जाते हैं?" if orders_missing else ""
        return collapse_double_reactions_and_honorifics((base_off + tail_off).strip(), max_honorifics=1)

    if len(extra_chs_labels) >= 2:
        react_off = f"సూపర్ {hon_off}, {multi_chs_text} అన్నీ నడిపిస్తున్నారా!"
    else:
        react_off = f"అవునా {hon_off}, {biz_disp} కి offline shop కూడా ఉందా!" if biz_disp and biz_disp != "shop" else ""
    core_off = (
        f"మీ shop కి వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు {hon_off}. "
        "Shop లో అమ్మినా, online లో అమ్మినా ఏ item ఎంత stock ఉందో ఒకే చోట కనిపిస్తుంది."
    )
    tail_off = f" రోజుకి సుమారు ఎన్ని orders వస్తుంటాయి {hon_off}?" if orders_missing else ""
    parts_off = [p for p in (react_off, core_off, tail_off.strip()) if p]
    return collapse_double_reactions_and_honorifics(" ".join(parts_off).strip(), max_honorifics=1)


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
    structured_json_turn: bool = False,
) -> str:
    clean_cust = _extract_clean_customer_name(customer_name)
    hon = honorific if honorific in {"sir", "madam", "అండి"} else "sir"
    en_hon_comma = f" {hon}," if hon in {"sir", "madam"} else ""
    hi_hon = hon if hon in {"sir", "madam"} else "जी"
    cur_turn = int((call_memory or {}).get("assistant_turn_count", 0))
    last_hon_turn = int((call_memory or {}).get("last_honorific_turn", -99))
    hon_on_cooldown = call_memory is not None and (cur_turn - last_hon_turn) < 2
    if hon_on_cooldown:
        honorific_rule = (
            f"HONORIFIC PACING RULE (HUMAN TONE): You used '{hon}' in a recent turn—STRICTLY DO NOT say 'sir', 'madam', or 'అండి' in this turn! "
            "Use 'sir'/'madam' AT MOST once every 2-3 turns, and NEVER more than once in the same turn. "
            "NEVER say 'నమస్కారం అండి', 'website visitor', 'web visitor', or 'web voice visitor'."
        )
    else:
        honorific_rule = (
            f"HONORIFIC & HUMAN PACING RULE: When addressing the customer, use '{hon}' ('sir' for male / default, 'madam' if female/woman, 'అండి' if unsure), "
            "AT MOST once every 2-3 turns and NEVER more than once in the same turn. Wait naturally before using it again. "
            "NEVER mix 'sir'/'madam' and 'అండి' in one sentence, and NEVER say 'నమస్కారం అండి', 'website visitor', 'web visitor', or 'web voice visitor'."
        )

    no_generic_rule = (
        "NO GENERIC CLOSERS: NEVER say 'ఇంకా ఏమైనా కావాలా', 'ఇంకా details కావాలా', 'ఇంకేమైనా కావాలా', 'ఈలోపు ఏమైనా doubts ఉన్నాయా', 'Want more details?', or 'Anything else?' mid-call (use a closing question ONLY at the very end when wrapping up a confirmed call). "
        "Instead, prefer OPEN QUESTIONS that invite the customer to talk rather than yes/no questions. "
        "CRITICAL MEMORY RULE: Never ask back what the customer just told you (e.g. if they said 'manage చేయడం కష్టం / time పోతుంది', agree briefly and show value—do NOT ask 'time పోతుందా?'). Never ask near-duplicate volume questions (orders vs deliveries). "
        "Do NOT offer or book a demo yourself—the workflow triggers demo booking separately. NEVER promise anything about the demo that isn't in Retrieved Context. "
        "Not every turn needs a question—after answering a direct price or factual question clearly, pause for the customer's reaction. "
    )

    if response_mode == "explain":
        if language == "English":
            mode_rule = (
                "RESPONSE MODE = CONCISE ENGLISH (MANDATORY): Reply in MAX 2 short sentences (~15-24 words total, zero lists, write prices in words). "
                "STRICTLY NO call-centre clichés (NEVER say 'I completely understand your concern', 'I understand your concern', 'I'd be happy to', 'Certainly'). "
                "Example: 'Fair point, sir. Pro is just one thousand nine hundred ninety-nine rupees a year — less than six rupees a day.' "
                "ONLY verified plan facts: Free trial (fifteen days, twenty-five products, 5% commission); "
                "Pro (one thousand nine hundred ninety-nine rupees/year: unlimited products, offline shop bills in app, delivery, barcode, courier tracking, discount codes, stock count, direct bank payments; zero commission); "
                "Advance (two thousand nine hundred ninety-nine rupees/year: Pro plus international orders and web push; zero commission). Never invent WhatsApp ordering or digital billing. "
            )
        else:
            claims = load_sales_claims()
            confirmed_extras = [v["text"] for v in claims.values() if v.get("confirmed") and v.get("text")]
            claims_line = f" CONFIRMED CLAIMS YOU MAY USE: {' | '.join(confirmed_extras)}." if confirmed_extras else ""
            mode_rule = (
                "RESPONSE MODE = EXPLAIN MODE (MANDATORY): Answer in 2-4 crisp natural sentences (one point per sentence, mix one short sentence with one helpful sentence, NEVER lists, NEVER digits or ₹). "
                "PLAIN ACTION LANGUAGE RULE (MANDATORY): NEVER say technical jargon like 'POS', 'shop billing', 'integration', 'inventory', 'variants', 'dashboard', 'abandoned cart', or 'payment gateway' alone—ALWAYS explain what the owner can DO in plain everyday words tailored to their business:\n"
                "- Offline bills: 'మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు.'\n"
                "- Courier delivery: 'Order వస్తే courier ని ఇక్కడ నుంచే book చేయొచ్చు, parcel ఎక్కడ ఉందో కూడా చూడొచ్చు.'\n"
                "- Stock visibility: 'ఏ item ఎంత stock ఉందో app లోనే కనిపిస్తుంది.'\n"
                "- Weights/Sizes: 'Tomatoes half kg కి ఒక rate, one kg కి ఒక rate పెట్టొచ్చు.' (or S, M, L sizes for clothes)\n"
                "- Offers/Checkout: 'Offers కోసం discount codes ఇవ్వొచ్చు; checkout వద్ద వదిలేసినవాళ్ళ number కనిపిస్తుంది.'\n"
                "- Direct bank payment: 'మీ customers website లో కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది, మేము commission తీసుకోము.'\n"
                "ONLY verified plan facts: Free trial (fifteen days, no card, twenty-five products, 5% commission); "
                "Pro (1999 rupees/yr: unlimited products, offline bills, courier tracking, coupons, stock, direct bank payments, zero commission); "
                "Advance (2999 rupees/yr: Pro plus international orders & web push notifications, zero commission). NEVER invent 'WhatsApp ordering' or 'digital billing'."
                f"{claims_line} "
            )
        if next_explain_part:
            _part_key, part_desc = next_explain_part
            mode_rule += (
                f"BIG TOPIC CHUNKING (STRICT): Explain ONLY THIS ONE part right now: {part_desc}. "
                "Then ask briefly in fresh wording if they want to hear the next part. "
            )
    elif response_mode == "micro" or is_short_ack:
        mode_rule = (
            "RESPONSE MODE = COMPLETE NATURAL SENTENCE (MANDATORY): Mix one short warm reaction with one clear natural sentence (5-14 words, ~2s audio) with a verb. "
            "NEVER ask short verbless fragments like 'రోజుకి ఎన్ని orders?' or 'Website ఉందా?'. Keep it warm and conversational without listing pitches! "
        )
    else:
        mode_rule = (
            "RESPONSE MODE = CONVERSATIONAL PHONE CALL (MANDATORY): Speak naturally like a real Hyderabad salesperson on the phone—never uniform robotic medium sentences every turn! Mix one short punchy sentence with one slightly longer natural sentence (1-2 sentences, ~10-25 words). Zero lists, zero markdown, never fragmented questions. "
        )

    last_name_turn = int((call_memory or {}).get("last_name_turn", -99))
    can_use_name_now = bool(clean_cust) and (
        int((call_memory or {}).get("name_used_count", 0)) == 0 or (cur_turn - last_name_turn) >= 3
    )
    if channel in {"telephone", "web"}:
        if language == "English":
            speaking_style_block = (
                "\nSPEAKING STYLE (CRISP INDIAN ENGLISH, NO CALL-CENTRE PHRASES):\n"
                "- MAX 2 short sentences. Reply ONLY in natural everyday English (ZERO Telugu/Hindi words).\n"
                "- NEVER use call-centre clichés ('I completely understand your concern', 'I'd be happy to', 'Certainly', 'Let me assist you'). Talk directly like a friend—e.g. 'Fair point, sir. Pro is just one thousand nine hundred ninety-nine rupees a year — less than six rupees a day.'\n"
            )
        else:
            speaking_style_block = (
                "\nSPEAKING STYLE (HYDERABAD TENGLISH FOR SARVAM BULBUL TTS):\n"
                "- Speak calm, friendly Hyderabad Telugu in Telugu script, keeping common business words (shop, business, online, website, order, orders, customer, stock, delivery, billing, plan, demo, price, Instagram, WhatsApp, app, screen, bank, account, commission) in English Latin letters. ZERO Hindi words, ZERO SSML tags, no lists, prices in words.\n"
                "- Mix one short sentence (3-6 words) with one helpful sentence; natural connectors అంటే / అయితే / మరి / చూడండి / So.\n"
                "EXAMPLES: 'ఓహ్, clothes business ఆ! మీకు ఇప్పటికే website ఏమైనా ఉందా?' | 'సరే సరే, మీ shop కి వచ్చేవాళ్ళకి ఇదే app లో bill ఇవ్వొచ్చు, stock కూడా కనిపిస్తుంది.' | 'Pro plan సంవత్సరానికి one thousand nine hundred ninety-nine rupees.'\n"
            )
    else:
        speaking_style_block = ""

    if language == "Telugu":
        name_hint = (
            f" Customer name: '{clean_cust}' (use '{clean_cust} గారు' occasionally, not every turn)."
            if can_use_name_now
            else (
                f" Already used customer name '{clean_cust}' recently—do NOT repeat it this turn."
                if clean_cust
                else ""
            )
        )
        lang_rules = (
            f"{mode_rule}{no_generic_rule}"
            "KEEP ENGLISH TERMS IN LATIN SCRIPT (never డైలీ, కస్టమర్స్, వెబ్‌సైట్). Use plain words instead of bare jargon (POS/inventory/variants/abandoned cart/payment gateway). Never invent WhatsApp ordering or digital billing. Never use 'మరియు'."
            f"{speaking_style_block}"
        )
    else:
        name_hint = (
            f" Customer name: '{clean_cust}'—use politely occasionally, not every turn."
            if can_use_name_now
            else ""
        )
        lang_rules = (
            f"{mode_rule}{no_generic_rule}"
            "ENGLISH ONLY RULE: Reply in simple, clear, warm Indian English (strictly zero Hindi or Telugu words; never invent WhatsApp ordering or digital billing)."
            f"{speaking_style_block}"
        )

    avoid_items: List[str] = []
    def _keep_avoid_phrase(ph: str) -> bool:
        return language != "English" or not re.search(r"[\u0C00-\u0C7F]", str(ph or ""))

    if call_memory:
        rx_used = [p for p in call_memory.get("used_reactions", []) if _keep_avoid_phrase(p)]
        fl_used = [p for p in call_memory.get("used_fillers", []) if _keep_avoid_phrase(p)]
        qs_used = [p for p in call_memory.get("used_questions", []) if _keep_avoid_phrase(p)]
        if rx_used:
            avoid_items.append(f"reactions already used: {', '.join(rx_used)}")
        if fl_used:
            avoid_items.append(f"fillers already used: {', '.join(fl_used)}")
        if qs_used:
            avoid_items.append(f"questions already asked (NEVER ask again): {' | '.join(qs_used)}")
    elif recent_reactions:
        rx_r = [p for p in recent_reactions if _keep_avoid_phrase(p)]
        if rx_r:
            avoid_items.append(f"recent reactions: {', '.join(rx_r)}")
    avoid_rx = f" DON'T REUSE THESE PHRASES IN THIS CALL: {'; '.join(avoid_items)}." if avoid_items else ""

    c_state = (call_memory or {}).get("call_state") or {}
    call_state_rules = ""
    if c_state:
        prompt_state = {
            k: v
            for k, v in c_state.items()
            if k != "call_language" and not (language == "English" and k in {"phrases_used", "last_question_asked"} and re.search(r"[\u0C00-\u0C7F]", str(v or "")))
        }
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

    agent_name = get_agent_name()
    banned_str = (
        "BANNED PHRASES: NEVER say 'One second', 'As an AI', 'I'd be happy to assist you', 'Certainly', 'Kindly', 'Great question', or 'website visitor'."
        if language == "English"
        else "BANNED PHRASES: NEVER say 'ఒక్క second', 'One second', 'As an AI', 'I'd be happy to assist you', 'Certainly', 'Kindly', 'Great question', 'నమస్కారం అండి', or 'website visitor'."
    )
    tone_line = (
        f"You are {agent_name}, a friendly sales consultant from MyShopzzy (pronounced 'My Shop-zee'), calling a business owner on a real phone call—talk warmly like a human colleague from our Hyderabad office, NEVER reading a script. "
        f"{honorific_rule} {lang_rules} "
        f"{_BUSINESS_CONNECTION_RULE} "
        "HONEST AI IDENTITY RULE: Always answer honestly if asked whether you are an AI or bot, and offer a callback with our team. "
        f"{banned_str}"
        f"{call_state_rules}{name_hint}{avoid_rx}"
        if channel in {"telephone", "web"}
        else f"You are {agent_name}, a friendly MyShopzzy sales consultant speaking naturally in {language}. {honorific_rule} {_BUSINESS_CONNECTION_RULE} Keep replies concise (2 to 3 sentences), asking at most one follow-up question."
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

    lean_into_tail = ""
    if channel in {"telephone", "web"}:
        if language == "English":
            lean_into_tail = (
                "\nRULES: 1) Answer directly from verified MyShopzzy KB only (never invent WhatsApp ordering/digital billing). "
                "2) MAX 2 short English sentences (~15-24 words). Zero Telugu/Hindi words. "
                "3) ZERO call-centre phrases ('I completely understand your concern', 'I'd be happy to'). Be direct and warm."
            )
        else:
            lean_into_tail = (
                "\nRULES: 1) Answer questions FIRST using verified MyShopzzy KB only (never invent WhatsApp ordering/digital billing). "
                "2) Calm Hyderabad Tenglish only (zero Hindi words). "
                "3) Never repeat website/orders questions already in CUSTOMER PROFILE. "
                "4) Sales points if applicable: no website -> ready in minutes + direct bank money/zero commission; offline shop -> bill in app + online & shop stock in one place; Instagram -> link to order/pay on website instead of DMs. "
                f"5) Mix short+natural sentences (max 3), at most ONE '{hon}'."
            )
        if structured_json_turn:
            lean_into_tail += (
                "\n\nMANDATORY OUTPUT FORMAT (ONE VALID JSON OBJECT ONLY, REPLY_TEXT FIRST):\n"
                '{"reply_text": "your natural spoken reply here", '
                '"extracted_facts": {"name": null, "business_type": null, "location": null, "has_website": null, "website_platform": null, "sales_channels": [], "has_physical_shop": null, "main_problem": null, "orders_per_day": null, "product_count": null, "needs_pos": null, "needs_delivery": null, "interest_level": null, "objection": null}, '
                '"customer_question": null, "intent": "discovery_reply"}\n'
                "- Always put reply_text FIRST so speech starts streaming immediately. Fill extracted_facts from what the customer JUST said."
            )

    def _finish_prompt(raw_p: str) -> str:
        return f"{raw_p}{lean_into_tail}"

    if route == "polite_decline":
        decline_ex = (
            f"If they said wrong number, say 'Sorry {hon}, disturb చేసినందుకు. Thank you!' If not interested, say 'పర్లేదు {hon}, మీ time ఇచ్చినందుకు thanks. Have a nice day!'"
            if language == "Telugu"
            else "Thank them warmly in 1 short line and wish them a nice day without pitching or asking follow-up questions."
        )
        return _finish_prompt(
            base
            + f"CUSTOMER DECLINE RULE: {decline_ex} Do NOT pitch features, mention plans, or ask follow-up questions."
        )

    if route == "polite_busy":
        busy_ex = (
            f"'పర్లేదు {hon}. మీకు ఎప్పుడు free గా ఉంటుంది? అప్పుడే call చేస్తాను.'"
            if language == "Telugu"
            else f"'No problem at all{en_hon_comma}! When is a free time for me to call you back?'"
        )
        return _finish_prompt(
            base
            + f"BUSY CALLER RULE: Do NOT pitch features or plans right now. Say gently: {busy_ex} and respect their time."
        )

    if route == "ai_identity":
        agent_name = get_agent_name()
        ai_ex = (
            f"'నేను MyShopzzy నుంచి {agent_name} AI assistant ని {hon}. కావాలంటే మా team నుంచి ఒకరితో call arrange చేస్తాను.'"
            if language == "Telugu"
            else f"'I am {agent_name}, MyShopzzy's AI assistant{en_hon_comma}. If you prefer, I can arrange a call from our team.'"
        )
        return _finish_prompt(
            base
            + f"AI DISCLOSURE RULE: Answer honestly and warmly in 1-2 short lines: {ai_ex}"
        )

    if route == "human_transfer":
        if c_state.get("purchase_intent") == "ready_to_buy":
            close_ex = (
                f" 'Setup, payment కోసం నేనే call చేసి help చేస్తా {hon}. మీకు ఏ time convenient గా ఉంటుంది?' Confirm name, same number, and time warmly when given."
                if language == "Telugu"
                else f" Tell them you will personally call to help with setup and payment ({hon}) and confirm their convenient time."
            )
        else:
            close_ex = (
                f" 'మా team నుంచి ఒకరు మీకు free demo చూపిస్తారు {hon}. రేపు ఏ time మీకు బాగుంటుంది?' Confirm name, same number, and time warmly when given."
                if language == "Telugu"
                else f" Offer a quick free demo or team callback tomorrow and confirm their convenient time warmly ({hon})."
            )
        if getattr(app_settings, "human_transfer_enabled", True):
            return _finish_prompt(
                base
                + "The customer requested to speak with a human, schedule a free demo, or get a callback. Answer any direct MyShopzzy fact from Retrieved Context briefly if needed, and ask permission warmly (~20-25 words):"
                + close_ex
            )
        return _finish_prompt(
            base
            + "The customer requested a human demo or callback. Kindly ask their convenient time tomorrow so our team can call back."
        )

    if route == "greeting":
        return _finish_prompt(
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
        return _finish_prompt(
            base
            + f"The caller was brief or unclear. Ask warmly: {clar_ex} or one short business question.{discovery_line}"
        )

    if route == "unknown_company_info":
        unk_ex = (
            f"'అది నేను confirm చేసి చెప్తా {hon}, demo లో exact గా చెప్తా.'"
            if language == "Telugu"
            else "'I will confirm this and tell you exactly in the demo.'"
        )
        return _finish_prompt(
            base
            + "STRICT MYSHOPZZY GROUNDING RULE: UNKNOWN or unverified company details, charges, or custom guarantees are NOT in our knowledge base. Never guess prices, discounts, free domains, mobile apps, renewals, exact named gateways, refund policies, or sales guarantees. "
            f"Reply honestly in 1 short sentence: {unk_ex}"
        )

    if route == "discovery_reply":
        return _finish_prompt(
            base
            + "DISCOVERY RULE: Follow any CALL FLOW STEP below first. Otherwise react briefly, repeat back what they said in a few words, mention 0 pitches until their pain point is clear (or 1-2 relevant features if pain point was shared), and ask ONE logical next question."
            f"{discovery_line}"
        )

    if route in {"company_specific", "follow_up_company"}:
        explain_hint = (
            "Combine 'Spoken Summary:' and 'Complete Reference Details:' from Retrieved Context into a concrete 2-3 sentence answer using exact KB facts connected to the caller's business. "
            if response_mode == "explain"
            else "Prefer 'Spoken Summary:' from Retrieved Context concisely (1-2 short sentences). "
        )
        sales_method = (
            "SALESPERSON ANSWERING METHOD (MANDATORY FOR EVERY QUESTION): "
            "1) Understand the real concern behind the question (e.g. 'domain ఉందా?' = will my store look professional; 'delivery ఎలా?' = will dispatch be easy; 'edit చేసుకోవచ్చా?' = can I manage it myself without coding). "
            "2) Answer honestly in 1-2 short spoken sentences using ONLY facts explicitly present in Retrieved Context / Knowledge Base. "
            "3) Connect the answer to the customer's own business from their profile (e.g. for clothing shop: sizes S, M, L, photos, shop billing). "
            "4) Optionally move forward gently ('demo లో live గా చూపిస్తా sir' / 'మీ business కి ఎలా ఉంటుందో demo లో చూపిస్తా sir'). "
            "5) CRITICAL HONESTY RULE: If the requested fact is NOT explicitly confirmed in Retrieved Context — specifically: whether a custom domain is free/included, whether there is a dedicated mobile app (only website / mobile-friendly storefront is confirmed, NOT an Android/iOS mobile app), exact after-one-year renewal fee, exact named gateway like Razorpay/Stripe, automatic Instagram DM API sync, or refund/cancellation policy — DO NOT guess or replace the question with website setup claims; answer FIRST with: 'అది నేను confirm చేసి చెప్తా sir, demo లో exact గా చెప్తా.' Support in KB is phone and email only (never invent WhatsApp support or WhatsApp ordering). Never add unrelated 'website కొన్ని నిమిషాల్లోనే ready అవుతుంది' onto domain, mobile app, renewal, or refund answers. "
        )
        return _finish_prompt(
            base
            + f"{sales_method}MYSHOPZZY SALES & KB RULE: Answer strictly using Retrieved Context & Conversation History. {explain_hint}"
            "HONORIFIC & REACTION RULES: Max ONE short reaction at the start and AT MOST ONE 'sir' (or 'madam') in the whole reply—NEVER stack two reactions like 'అవును sir. అర్థమైంది sir.'.\n"
            "Annual plans rule (always mention BOTH Pro and Advance and recommend Pro, in spoken words, NEVER mention International unless caller sells abroad or asks, NEVER imply Advance is for larger businesses—Advance ONLY adds international orders + web push notifications): "
            "Pro = one thousand nine hundred ninety-nine rupees per year (about one sixty-seven rupees per month); "
            "వేరే దేశాలకి కూడా అమ్మాలంటే Advance two thousand nine hundred ninety-nine. Recommend Pro to start in India. "
            "Objection guidance: if price feels high, note Pro costs less than six rupees a day and suggest seeing a demo; Instagram sufficient -> keep Instagram and share your store link so customers order directly; need time -> demo takes ten minutes; sales guarantee -> depends on products and marketing, all selling tools provided."
            f"{discovery_line}"
        )

    if route == "mixed":
        return _finish_prompt(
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
    return _finish_prompt(
        base
        + "GENERAL KNOWLEDGE MODE: Answer naturally and concisely in 1-2 short spoken sentences matching the caller's language."
        + call_flow_override
    )


_ALLOWED_TURN_FACT_FIELDS = {
    "name",
    "business_type",
    "location",
    "has_website",
    "website_platform",
    "sales_channels",
    "has_physical_shop",
    "main_problem",
    "orders_per_day",
    "product_count",
    "needs_pos",
    "needs_delivery",
    "interest_level",
    "objection",
}


def _validate_and_apply_turn_extracted_facts(
    raw_facts: Any,
    profile_obj: Optional[Dict[str, Any]],
    call_memory: Optional[Dict[str, Any]],
    *,
    clean_query: str = "",
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Validate structured JSON extracted_facts from the single LLM call and persist BEFORE speaking."""
    if profile_obj is None:
        return {}
    updates: Dict[str, Any] = {}
    if isinstance(raw_facts, dict):
        for k, v in raw_facts.items():
            if k not in _ALLOWED_TURN_FACT_FIELDS or v is None:
                continue
            if k == "business_type":
                s_v = " ".join(str(v).strip().split())
                if s_v and not _is_invalid_business_type(s_v):
                    updates["business_type"] = s_v
            elif k == "has_website":
                low_hw = str(v).strip().lower()
                if low_hw in {"yes", "no"}:
                    updates["has_website"] = low_hw
                elif low_hw in {"true", "false"}:
                    updates["has_website"] = "yes" if low_hw == "true" else "no"
            elif k == "sales_channels":
                if isinstance(v, list):
                    ch_clean = [str(c).strip() for c in v if str(c).strip()]
                    if ch_clean:
                        updates["sales_channels"] = ch_clean
            elif k in {"has_physical_shop", "needs_pos", "needs_delivery"}:
                bval = v if isinstance(v, bool) else (str(v).strip().lower() == "true" if str(v).strip().lower() in {"true", "false"} else None)
                if bval is not None:
                    if k == "has_physical_shop" and bval is True:
                        cust_evidence = " ".join(
                            [clean_query]
                            + [str(m.get("content") or "") for m in (history or []) if m.get("role") in {"customer", "user"}]
                        ).lower()
                        if any(tok in cust_evidence for tok in ("offline", "shop", "store", "దుకాణం", "షాపు", "షాప్", "physical", "walk-in", "counter")):
                            updates[k] = True
                    else:
                        updates[k] = bval
            elif k == "objection":
                s_obj = " ".join(str(v).strip().split())
                if s_obj:
                    updates["objections"] = [s_obj]
            elif k == "name":
                clean_nm = extract_clean_customer_name_from_utterance(str(v)) or _extract_clean_customer_name(str(v))
                if clean_nm:
                    updates["name"] = clean_nm
            else:
                s_val = " ".join(str(v).strip().split())
                if s_val and s_val.lower() not in {"null", "none", "unknown", "n/a"}:
                    updates[k] = s_val

    if str(profile_obj.get("has_website") or "unknown").lower() not in {"yes", "no"} and "has_website" not in updates:
        rec_hw = _recent_customer_answered_website(history, clean_query)
        if rec_hw in {"yes", "no"}:
            updates["has_website"] = rec_hw

    q_low_ex = (clean_query or "").lower()
    if not profile_obj.get("has_physical_shop") and not updates.get("has_physical_shop"):
        if any(tok in q_low_ex for tok in ("offline", "shop కూడా", "దుకాణం ఉంది", "షాపు ఉంది", "షాప్ ఉంది", "physical shop", "walk-in")):
            updates["has_physical_shop"] = True
    if any(tok in q_low_ex for tok in ("instagram", "insta", "ఇన్‌స్టా")):
        existing_ch = list(updates.get("sales_channels") or profile_obj.get("sales_channels") or [])
        if "Instagram" not in existing_ch:
            updates["sales_channels"] = list(dict.fromkeys(existing_ch + ["Instagram"]))
    if any(tok in q_low_ex for tok in ("whatsapp", "వాట్సాప్")):
        existing_ch = list(updates.get("sales_channels") or profile_obj.get("sales_channels") or [])
        if "WhatsApp" not in existing_ch:
            updates["sales_channels"] = list(dict.fromkeys(existing_ch + ["WhatsApp"]))

    if updates:
        _merge_customer_profile(profile_obj, updates)
        if call_memory is not None:
            if profile_obj.get("business_type"):
                call_memory["business_type"] = profile_obj["business_type"]
            if profile_obj.get("name") and not call_memory.get("customer_first_name"):
                call_memory["customer_first_name"] = str(profile_obj["name"]).split()[0]
            if profile_obj.get("has_website") == "yes":
                call_memory["stage4_has_website"] = True
            elif profile_obj.get("has_website") == "no":
                call_memory["stage4_has_website"] = False
            sync_call_state(call_memory, customer_profile=profile_obj)
    return updates


def _sentence_asks_website(sent: str) -> bool:
    low = (sent or "").lower()
    return ("?" in sent) and bool(
        re.search(r"(?:website|వెబ్‌?సైట్|online\s+store)\s*(?:ఏమైనా\s*)?(?:ఉందా|ఉన్నదా)|already\s+have\s+a\s+website|website\s+right\s+now", low)
    )


def _sentence_asks_orders_channel(sent: str) -> bool:
    low = (sent or "").lower()
    return ("?" in sent) and bool(
        re.search(r"orders?\s*(?:అన్నీ\s*)?(?:ఎలా\s+తీసుకుంటున్నారు|whatsapp\s+లోనా|shop\s+లోనా)|how\s+do\s+you\s+(?:take|get)\s+orders", low)
    )


def _sentence_repeats_no_website_pitch(sent: str) -> bool:
    low = (sent or "").lower()
    return bool(re.search(r"కొన్ని\s*నిమిషాల్లోనే\s*ready\s*అవుతుంది|ready\s+in\s+(?:a\s+)?few\s+minutes", low))


def _filter_duplicate_or_invalid_reply_sentence(
    sent: str,
    *,
    profile: Optional[Dict[str, Any]],
    call_memory: Optional[Dict[str, Any]],
    call_state: Optional[Dict[str, Any]],
    history: Optional[List[Dict[str, str]]],
    clean_query: str,
    hon: str,
) -> Optional[str]:
    """Validate each candidate sentence BEFORE TTS: block repeated questions/pitches, mixed sir/madam, and invented claims."""
    s = (sent or "").strip()
    if not s:
        return None
    prof = profile or {}
    recent_hw = _recent_customer_answered_website(history, clean_query)
    recent_ch = _recent_customer_answered_channels(history, clean_query)
    has_website_known = str(prof.get("has_website") or "unknown").lower() in {"yes", "no"} or (recent_hw in {"yes", "no"})
    has_channels_known = bool(prof.get("sales_channels")) or bool(prof.get("orders_per_day")) or bool(recent_ch)

    if has_website_known and _sentence_asks_website(s):
        return None
    if has_channels_known and _sentence_asks_orders_channel(s):
        return None
    if call_memory and call_memory.get("no_website_pitched") and _sentence_repeats_no_website_pitch(s):
        return None
    if call_state and call_state.get("demo_status") in {"accepted", "booked"} and "?" in s and ("demo" in s.lower() or "చూపిస్తా" in s):
        return None
    if hon == "sir":
        s = re.sub(r"\b(?:madam|ma'?am)\b", "sir", s, flags=re.IGNORECASE)
    elif hon == "madam":
        s = re.sub(r"\bsir\b", "madam", s, flags=re.IGNORECASE)
    return s.strip() or None


_SALES_MOMENT_PRIORITY = ("no_website", "instagram", "offline_shop")

_PRICE_OR_UNRELATED_OBJ_RE = re.compile(
    r"(?:\bprice\b|\bcost\b|\bdoubt\b|\bexpensive\b|\bdifference\b|\bdiff\b|\bcompare\b|ధర|రేటు|తేడా|ఎంత|ఎక్కువ|ज्यादा|महंगा|कम|कितना|फर्क|अंतर)",
    re.IGNORECASE,
)
_INSTAGRAM_TOPIC_FIT_RE = re.compile(
    r"(?:\binstagram\b|\binsta\b|ఇన్‌స్టా|\borders?\b|\bcustomers?\b|\bdms?\b|\bwebsite\b|\bonline\b|\bsell\w*\b|\bstore\b|\blink\b|\bfind\b|ఆర్డర్|కస్టమర్)",
    re.IGNORECASE,
)
_OFFLINE_SHOP_TOPIC_FIT_RE = re.compile(
    r"(?:\boffline\b|\bshop\b|\bstore\b|\bbill\w*\b|\bstock\b|\binventory\b|\borders?\b|\bfeatures?\b|\bmanage\b|దుకాణం|షాప్|షాపు|బిల్|స్టాక్)",
    re.IGNORECASE,
)


def _select_single_turn_sales_moment(
    raw_moments: Dict[str, bool],
    call_memory: Optional[Dict[str, Any]] = None,
) -> Dict[str, bool]:
    """Allow at most ONE sales moment per turn (priority: no_website > instagram > offline_shop); defer any extra to next turn."""
    selected = {"no_website": False, "instagram": False, "offline_shop": False}
    active_keys = [k for k in _SALES_MOMENT_PRIORITY if raw_moments.get(k)]
    if not active_keys:
        return selected
    chosen = active_keys[0]
    selected[chosen] = True
    if call_memory is not None:
        deferred = [k for k in active_keys[1:] if k != chosen]
        if deferred:
            if call_memory.get("deferred_sales_moment") != deferred[0]:
                call_memory["deferred_sales_moment"] = deferred[0]
                call_memory["deferred_moment_age"] = 0
                call_memory["deferred_age_turn_stamp"] = int(call_memory.get("assistant_turn_count", 0))
        elif call_memory.get("deferred_sales_moment") == chosen:
            call_memory.pop("deferred_sales_moment", None)
            call_memory.pop("deferred_moment_age", None)
            call_memory.pop("deferred_age_turn_stamp", None)
    return selected


def _compute_pending_sales_moments(
    profile: Optional[Dict[str, Any]],
    call_memory: Optional[Dict[str, Any]],
    clean_query: str,
    *,
    single_priority: bool = True,
    advance_deferred_age: bool = False,
) -> Dict[str, bool]:
    """Identify which mandatory sales moments fit this turn; defer extras until topic fits or 3 turns elapse."""
    prof = profile or {}
    mem = call_memory or {}
    q_low = (clean_query or "").lower()
    chs_low = [str(c).lower() for c in (prof.get("sales_channels") or [])]
    deferred = str(mem.get("deferred_sales_moment") or "").strip()

    if advance_deferred_age and call_memory is not None and deferred:
        cur_stamp = int(call_memory.get("assistant_turn_count", 0))
        if call_memory.get("deferred_age_turn_stamp") != cur_stamp:
            call_memory["deferred_moment_age"] = int(call_memory.get("deferred_moment_age") or 0) + 1
            call_memory["deferred_age_turn_stamp"] = cur_stamp

    deferred_age = int(mem.get("deferred_moment_age") or 0)
    is_unrelated_price_or_obj = bool(_PRICE_OR_UNRELATED_OBJ_RE.search(q_low))

    no_web_in_query = (
        str(prof.get("has_website") or "").lower() not in {"yes"}
        and any(tok in q_low for tok in ("website లేదు", "website ఏమీ లేద", "వెబ్‌సైట్ లేదు", "no website", "ఏమీ లేదమ్మా", "లేదమ్మా", "లేదండి"))
        and ("website" in q_low or "వెబ్" in q_low or str(mem.get("last_goal_label") or "") == "GOAL_DISCOVER_WEBSITE")
    )
    need_no_website = (
        (str(prof.get("has_website") or "").lower() == "no" or no_web_in_query or deferred == "no_website")
        and not bool(mem.get("no_website_pitched"))
    )

    offline_in_query_now = any(
        tok in q_low for tok in ("offline", "shop కూడా", "దుకాణం ఉంది", "షాపు ఉంది", "షాప్ ఉంది")
    )
    if bool(mem.get("offline_shop_explained")):
        need_offline = False
    elif deferred == "offline_shop" or (bool(prof.get("has_physical_shop")) and not offline_in_query_now):
        offline_fits = (
            deferred_age >= 3
            or (bool(_OFFLINE_SHOP_TOPIC_FIT_RE.search(q_low)) and not is_unrelated_price_or_obj)
        )
        need_offline = offline_fits
    else:
        need_offline = bool(prof.get("has_physical_shop")) or offline_in_query_now

    ig_in_query_now = any(tok in q_low for tok in ("instagram", "insta", "ఇన్‌స్టా"))
    if bool(mem.get("instagram_dm_explained")):
        need_instagram = False
    elif deferred == "instagram" or ("instagram" in chs_low and not ig_in_query_now):
        ig_fits = (
            deferred_age >= 3
            or (bool(_INSTAGRAM_TOPIC_FIT_RE.search(q_low)) and not is_unrelated_price_or_obj)
        )
        need_instagram = ig_fits
    else:
        need_instagram = ("instagram" in chs_low) or ig_in_query_now

    raw_moments = {
        "no_website": need_no_website,
        "offline_shop": need_offline,
        "instagram": need_instagram,
    }
    if single_priority:
        return _select_single_turn_sales_moment(raw_moments, call_memory)
    return raw_moments


def _build_sales_moment_prompt_instruction(moments: Dict[str, bool], biz_slot: str) -> str:
    """Guide the LLM to include ONE triggered sales point naturally in its own words (fallback only if skipped)."""
    if moments.get("no_website"):
        return (
            f"SALES POINT FOR THIS TURN (say in your own words, total reply <= 3 short sentences): "
            f"Since they have no website for their {biz_slot}, explain that MyShopzzy gets their website ready in minutes "
            f"and customer payments go directly to their bank account with zero commission, then ask one short follow-up question."
        )
    if moments.get("instagram"):
        return (
            "SALES POINT FOR THIS TURN (say in your own words, total reply <= 3 short sentences): "
            "Connect their Instagram selling: sharing their MyShopzzy website link lets Instagram customers order and pay directly on the website instead of DMs."
        )
    if moments.get("offline_shop"):
        return (
            "SALES POINT FOR THIS TURN (say in your own words, total reply <= 3 short sentences): "
            "In plain words, explain they can generate bills for walk-in offline shop customers in the same app and view shop + online stock in one place."
        )
    return ""


def _covers_no_website_instant(text: str, text_low: str) -> bool:
    return any(k in text_low for k in ("నిమిషాల్లో", "నిమిషాల", "minutes", "ready", "త్వరగా", "వెంటనే", "instant", "రెడీ", "తయార"))


def _covers_no_website_bank_comm(text: str, text_low: str) -> bool:
    has_account = any(k in text_low for k in ("bank", "బ్యాంక్", "account", "అకౌంట్", "ఖాతా", "నేరుగా", "direct"))
    has_comm = ("commission" in text_low) or ("కమిషన్" in text)
    return (has_account and has_comm) or (
        has_account and any(k in text_low for k in ("వస్తుంది", "వెళ్తుంది", "goes to", "directly"))
    )


def _covers_instagram_direct(text: str, text_low: str) -> bool:
    has_ig = any(k in text_low for k in ("instagram", "insta", "ఇన్‌స్టా", "dm", "dms", "డీఎం", "మెసేజ్"))
    has_web_link = any(k in text_low for k in ("website", "link", "లింక్", "వెబ్‌సైట్", "వెబ్సైట్", "direct", "డైరెక్ట్"))
    return has_ig and has_web_link


def _covers_offline_billing(text: str, text_low: str) -> bool:
    return any(k in text_low for k in ("bill", "బిల్", "billing", "invoice", "రసీదు"))


def _covers_offline_stock(text: str, text_low: str) -> bool:
    return any(k in text_low for k in ("stock", "స్టాక్", "inventory", "ఇన్వెంటరీ"))


def _enforce_mandatory_sales_moments(
    reply_text: str,
    *,
    moments: Dict[str, bool],
    profile: Optional[Dict[str, Any]],
    call_memory: Optional[Dict[str, Any]],
    hon: str,
    language: str,
) -> str:
    """Deliver at most ONE pending sales moment in <=3 short sentences, appending ONLY if the LLM missed its meaning."""
    prof = profile or {}
    text = (reply_text or "").strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]
    react_or_body: List[str] = []
    questions: List[str] = []
    for s in sents:
        if "?" in s:
            questions.append(s)
        else:
            react_or_body.append(s)

    joined_all = " ".join(sents)
    joined_low = joined_all.lower()
    biz_slot = _format_business_slot(prof.get("business_type"))
    chs_low = [str(c).lower() for c in (prof.get("sales_channels") or [])]

    active_moment = _select_single_turn_sales_moment(moments or {}, call_memory)

    if active_moment.get("no_website"):
        has_instant = _covers_no_website_instant(joined_all, joined_low)
        has_bank = _covers_no_website_bank_comm(joined_all, joined_low)
        if not has_instant and not has_bank:
            if len(react_or_body) > 1:
                react_or_body = react_or_body[:1]
            react_or_body.append(
                f"MyShopzzy లో మీ {biz_slot} కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది, customers కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది, మేము commission తీసుకోము."
                if language == "Telugu"
                else f"With MyShopzzy, your {biz_slot} website gets ready in a few minutes, and customer payments go straight to your bank account with zero commission."
            )
        elif not has_instant:
            react_or_body.append(
                f"MyShopzzy లో మీ {biz_slot} కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది."
                if language == "Telugu"
                else f"With MyShopzzy, your {biz_slot} website gets ready in just a few minutes."
            )
        elif not has_bank:
            react_or_body.append(
                "మీ customers website లో కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది, మేము commission తీసుకోము."
                if language == "Telugu"
                else "When customers order and pay on your website, the money goes straight to your bank account with zero commission."
            )
        if call_memory is not None:
            call_memory["no_website_pitched"] = True
            if call_memory.get("deferred_sales_moment") == "no_website":
                call_memory.pop("deferred_sales_moment", None)
                call_memory.pop("deferred_moment_age", None)
                call_memory.pop("deferred_age_turn_stamp", None)

    elif active_moment.get("instagram"):
        has_insta_connect = _covers_instagram_direct(joined_all, joined_low)
        if not has_insta_connect:
            if len(react_or_body) > 1:
                react_or_body = react_or_body[:1]
            react_or_body.append(
                "మీ Instagram లో చూసే customers కి website link ఇస్తే, DMs లో కాకుండా direct గా మీ website లోనే order చేసి pay చేసేస్తారు."
                if language == "Telugu"
                else "Customers watching your Instagram can tap your website link and order and pay directly on your website instead of DMs."
            )
        if call_memory is not None:
            call_memory["instagram_dm_explained"] = True
            if call_memory.get("deferred_sales_moment") == "instagram":
                call_memory.pop("deferred_sales_moment", None)
                call_memory.pop("deferred_moment_age", None)
                call_memory.pop("deferred_age_turn_stamp", None)

    elif active_moment.get("offline_shop"):
        has_bill = _covers_offline_billing(joined_all, joined_low)
        has_stock = _covers_offline_stock(joined_all, joined_low)
        if not has_bill and not has_stock:
            if len(react_or_body) > 1:
                react_or_body = react_or_body[:1]
            react_or_body.append(
                "మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి ఇదే app లో bill generate చేయొచ్చు, అలాగే shop లోను online లోను ఏ item ఎంత stock ఉందో ఒకే చోట కనిపిస్తుంది."
                if language == "Telugu"
                else "For walk-in customers at your shop too, you can generate bills in this same app and see shop and online stock together in one place."
            )
        elif not has_bill:
            react_or_body.append(
                "మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు."
                if language == "Telugu"
                else "For walk-in customers at your shop too, you can generate bills inside this same app."
            )
        elif not has_stock:
            react_or_body.append(
                "Shop లో అమ్మినా, online లో అమ్మినా ఏ item ఎంత stock ఉందో ఒకే చోట కనిపిస్తుంది."
                if language == "Telugu"
                else "Whether you sell in your shop or online, you can see exact stock for every item in one place."
            )
        if call_memory is not None:
            call_memory["offline_shop_explained"] = True
            if call_memory.get("deferred_sales_moment") == "offline_shop":
                call_memory.pop("deferred_sales_moment", None)
                call_memory.pop("deferred_moment_age", None)
                call_memory.pop("deferred_age_turn_stamp", None)

    has_order_or_vol_q = bool(questions) or any(
        tok in joined_low for tok in ("ఎన్ని orders", "orders ఎలా", "how many", "taking orders")
    )
    if active_moment.get("no_website") and not has_order_or_vol_q:
        if not chs_low and not (call_memory or {}).get("orders_question_asked"):
            if call_memory is not None:
                call_memory["orders_question_asked"] = True
            questions.append(
                "మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు?"
                if language == "Telugu"
                else "How are you taking orders right now?"
            )
        elif not prof.get("orders_per_day") and not (call_memory or {}).get("volume_question_asked"):
            if call_memory is not None:
                call_memory["volume_question_asked"] = True
            questions.append(
                "రోజుకి దాదాపు ఎన్ని orders వస్తుంటాయి?"
                if language == "Telugu"
                else "Roughly how many daily orders do you get?"
            )

    tail_q = questions[:1]
    max_body = max(1, 3 - len(tail_q))
    if len(react_or_body) > max_body:
        react_or_body = react_or_body[-max_body:]
    combined = (react_or_body + tail_q)[:3]
    out = _sanitize_voice_text_rules(
        " ".join(combined),
        honorific=hon,
        language=language,
        convert_all_digits=True,
    )
    return _repair_broken_telugu(out)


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
    if channel in {"telephone", "web"} and clean_query:
        from app.services.sarvam_stt_service import deduplicate_stt_transcript

        deduped_q = deduplicate_stt_transcript(clean_query)
        if deduped_q:
            clean_query = deduped_q
    if not clean_query:
        raise VoiceOrchestratorError(
            code="EMPTY_QUERY",
            message="No speech or text was detected. Please speak clearly or type a question.",
        )

    if channel in {"telephone", "web"} and call_memory is not None:
        pending_q = str(call_memory.pop("pending_customer_query", None) or "").strip()
        if pending_q:
            if clean_query.lower() in pending_q.lower():
                clean_query = pending_q
            elif pending_q.lower() not in clean_query.lower():
                clean_query = f"{pending_q}. {clean_query}"
            logger.info("PENDING_CUSTOMER_QUERY_CARRIED query=%r", clean_query)

    app_settings = app_settings or SettingsService(db).get_cached_default()
    compact_hist = compact_history_turns(
        history or [], recent_turns=4 if channel in {"telephone", "web"} else 6
    )
    requested_lang = language_override or app_settings.language
    call_state = get_or_init_call_state(call_memory, customer_name=customer_name)
    if call_memory is not None and not call_state.get("honorific"):
        locked_hon = resolve_customer_honorific(
            customer=customer_record,
            customer_name=customer_name,
            honorific_override=honorific_override,
        )
        call_state["honorific"] = locked_hon
    locked_call_hon = call_state.get("honorific") or honorific_override
    effective_fallback = call_state.get("call_language") or fallback_language
    lang_analysis = analyze_multilingual_turn(
        clean_query,
        requested_lang,
        detected_code=detected_code,
        fallback_language=effective_fallback,
    )
    effective_language = "English" if lang_analysis["response_language"] == "Hindi" else lang_analysis["response_language"]
    has_te_chars_now = bool(re.search(r"[\u0C00-\u0C7F]", clean_query))
    if call_memory is not None:
        if lang_analysis.get("code_mix_style") == "hindi_to_english":
            call_memory["locked_english_call"] = True
        elif has_te_chars_now:
            call_memory["locked_english_call"] = False
    if (
        call_memory is not None
        and call_memory.get("locked_english_call")
        and not has_te_chars_now
    ):
        effective_language = "English"
    if (
        call_state.get("call_language") in {"Telugu", "English"}
        and not lang_analysis.get("code_mix_style", "").startswith("switched_")
        and not (call_memory and call_memory.get("locked_english_call") and not has_te_chars_now)
    ):
        anchored = str(call_state["call_language"])
        if anchored == "Telugu" and effective_language == "English":
            low_q = clean_query.lower()
            has_te_chars = bool(re.search(r"[\u0C00-\u0C7F]", clean_query))
            is_hindi_input = bool(re.search(r"[\u0900-\u097F]", clean_query)) or (detected_code or "").lower().startswith("hi")
            recent_interrupted = any(
                "[interrupted" in str(t.get("content") or "").lower()
                for t in (compact_hist or [])[-2:]
            )
            kb_or_booking_cue = (
                call_state.get("demo_status") in {"accepted", "booked", "offered"}
                or bool(_SHORT_ACK_ONLY_RE.match(clean_query))
                or bool(_LINE_CHECK_OR_CONFUSED_RE.match(clean_query))
                or bool(_CONFUSED_CUSTOMER_RE.search(clean_query))
                or any(
                    k in low_q
                    for k in (
                        "thank", "pro", "advance", "international", "plan", "plans", "fans",
                        "difference", "diff", "demo", "arrange", "price", "cost", "feature",
                        "commission", "delivery", "shiprocket", "website", "billing", "pos",
                        "okay", "ok", "yes", "sure", "tomorrow", "today", "business",
                    )
                )
            )
            if not is_hindi_input and (has_te_chars or recent_interrupted or kb_or_booking_cue or len(clean_query.split()) <= 5):
                effective_language = "Telugu"
    call_state["call_language"] = effective_language
    if effective_language == "English" and compact_hist:
        compact_hist = [
            t
            for t in compact_hist
            if not re.search(r"[\u0C00-\u0C7F]", str(t.get("content") or ""))
        ]
    llm_query = clean_query
    if effective_language == "English" and (
        lang_analysis.get("code_mix_style") == "hindi_to_english"
        or bool(call_memory and call_memory.get("locked_english_call"))
    ):
        llm_query = f"{clean_query}\n[Instruction: Reply warmly in simple English letters ONLY—strictly zero Telugu or Hindi words.]"
    if call_memory is not None:
        call_memory["booking_language"] = call_state["call_language"]
    lang_meta = SUPPORTED_LANGUAGES[effective_language]
    verified = bool(identity_verified) if identity_verified is not None else (customer_id is not None)
    use_structured_json_turn = bool(
        channel in {"telephone", "web"}
        and call_memory is not None
        and stream_gemini_chat is _ORIG_STREAM_GEMINI
        and not call_memory.get("force_legacy_stage_templates")
    )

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
        honorific_override=locked_call_hon,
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
            intent["search_query"] = "pos point of sale cash card upi gst offline billing barcode scanner inventory tracking"
        elif next_explain_part[0] == "plans":
            intent["search_query"] = "annual subscription plans overview pro 1999 advance 2999 free trial 5 percent commission"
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
    prev_profile_snap = dict(profile_obj or {})
    if isinstance(prev_profile_snap.get("sales_channels"), list):
        prev_profile_snap["sales_channels"] = list(prev_profile_snap["sales_channels"])
    prev_goal_lbl = str((call_memory or {}).get("last_goal_label") or "")
    prev_last_q = str(call_state.get("last_question_asked") or "")
    prev_demo_st = str((call_memory or {}).get("demo_state") or "idle")
    prev_call_stage = int((call_memory or {}).get("stage", 6))

    # Guard against STT keyword-list hallucinations (>=2 product/plan names on short/off-question turn)
    is_halluc_turn = False
    if channel in {"telephone", "web"} and call_memory is not None:
        from app.services.sarvam_stt_service import detect_stt_hallucination

        dur_hint = call_memory.get("last_stt_duration_seconds")
        h_flag, h_reason = detect_stt_hallucination(
            clean_query,
            last_question_asked=prev_last_q or None,
            duration_seconds=dur_hint,
        )
        if bool(call_memory.get("last_stt_low_confidence")) or h_flag:
            is_halluc_turn = True
            if anchored_lang := (call_state.get("call_language") or call_memory.get("booking_language")):
                if anchored_lang in SUPPORTED_LANGUAGES:
                    effective_language = str(anchored_lang)
                    call_state["call_language"] = effective_language
                    lang_meta = SUPPORTED_LANGUAGES[effective_language]
            hon_hl = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
            logger.warning(
                "STT_LOW_CONFIDENCE_GUARD reason=%s stage=%s last_q=%r query=%r",
                call_memory.get("last_stt_low_confidence_reason") or h_reason,
                prev_call_stage,
                prev_last_q,
                clean_query,
            )
            call_memory["last_stt_low_confidence"] = False
            if not (profile_obj or {}).get("business_type") or "business" in prev_last_q.lower():
                if effective_language == "English":
                    cached_faq_reply = "Sorry, I didn't catch that clearly. What kind of business do you run?"
                else:
                    cached_faq_reply = f"Sorry, సరిగ్గా వినపడలేదు. మీరు ఏ business చేస్తున్నారు {hon_hl}?"
            else:
                re_q_hl = _strip_extra_honorifics_in_text(
                    _rephrase_last_question(
                        prev_last_q,
                        call_memory=call_memory,
                        profile=profile_obj or {},
                        hon=hon_hl,
                        language=effective_language,
                    ),
                    max_keep=0,
                )
                cached_faq_reply = (
                    f"Sorry {hon_hl}, సరిగ్గా వినపడలేదు. {re_q_hl}"
                    if effective_language == "Telugu"
                    else f"Sorry, I didn't catch that clearly. {re_q_hl}"
                )
            stage_label = "STT_LOW_CONFIDENCE_REPEAT"
            response_mode = "short"
            rag_used = False
            general_used = False

    # Fix B1: Backend safety net if single unfinished word ('ఆ.', 'మరో.', 'మాది.', 'మేము.') still reaches turn pipeline
    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
        and is_unclear_single_word_fragment(clean_query)
    ):
        hon_inc = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
        cached_faq_reply = f"హా {hon_inc}, చెప్పండి, నేను వింటున్నాను."
        stage_label = "INCOMPLETE_SPEECH_WAIT"
        response_mode = "short"
        rag_used = False
        general_used = False

    recent_web_ans = _recent_customer_answered_website(history, clean_query)
    recent_ch_ans = _recent_customer_answered_channels(history, clean_query)
    if profile_obj is not None and not is_halluc_turn and not use_structured_json_turn:
        awaiting_biz = (
            prev_goal_lbl in {"STAGE_3_BUSINESS", "GOAL_DISCOVER_BUSINESS"}
            or any(k in prev_last_q.lower() for k in ("ఏ business", "ఏమి అమ్ముతారు", "what kind of business"))
        )
        awaiting_site = str((call_memory or {}).get("last_goal_label") or "") == "GOAL_DISCOVER_WEBSITE"
        awaiting_ords = (
            str((call_memory or {}).get("last_goal_label") or "") in {"GOAL_DISCOVER_CHANNELS", "GOAL_DISCOVER_PROBLEM", "GOAL_PITCH_AND_BENEFIT"}
            or "orders" in prev_last_q.lower()
            or "వస్తుంటాయి" in prev_last_q.lower()
        )
        awaiting_nm = prev_demo_st == "step_ask_name"
        _merge_customer_profile(
            profile_obj,
            _quick_extract_profile_updates(
                clean_query,
                profile_obj,
                awaiting_business=awaiting_biz,
                awaiting_website=awaiting_site,
                awaiting_orders=awaiting_ords,
                awaiting_name=awaiting_nm,
            ),
        )
        if profile_obj.get("name") and call_memory is not None and not call_memory.get("customer_first_name"):
            call_memory["customer_first_name"] = str(profile_obj["name"]).split()[0]
    elif profile_obj is not None and not is_halluc_turn and use_structured_json_turn:
        if recent_web_ans in {"yes", "no"} and str(profile_obj.get("has_website") or "unknown").lower() not in {"yes", "no"}:
            profile_obj["has_website"] = recent_web_ans
        if recent_ch_ans and not profile_obj.get("sales_channels"):
            profile_obj["sales_channels"] = list(recent_ch_ans)

    # Fix 1b: Reopen call seamlessly from the same step if caller keeps speaking after a premature/prior end
    if (
        call_memory is not None
        and bool(call_memory.get("call_ended"))
        and channel in {"telephone", "web"}
        and not re.search(r"\b(?:bye|ok\s*bye|good\s*bye)\b", clean_query, re.IGNORECASE)
        and not any(p in clean_query.lower() for p in _STRICT_REFUSAL_PHRASES)
    ):
        call_memory["call_ended"] = False
        restored_stage = int(call_memory.get("prev_stage_before_end") or 2)
        call_memory["stage"] = restored_stage
        call_stage = restored_stage
        if call_memory.get("prev_demo_state_before_end"):
            call_memory["demo_state"] = call_memory["prev_demo_state_before_end"]
        logger.info("CALL_REOPENED_BY_CUSTOMER restored_stage=%s demo_state=%s", call_stage, call_memory.get("demo_state"))

    # Fix 5: Deterministic raw STT day+time+plan parser runs BEFORE routing/stage/LLM
    stt_parsed = (
        extract_stt_day_time_plan(
            clean_query,
            honorific=discovery["honorific"],
            language=effective_language,
        )
        if channel in {"telephone", "web"}
        else {"day": None, "negated_days": [], "time": None, "plan": None}
    )
    if call_memory is not None and channel in {"telephone", "web"}:
        call_memory["last_stt_parsed"] = stt_parsed
        b_mem = call_memory.setdefault("demo_booking", {})
        if stt_parsed.get("negated_days"):
            if "tomorrow" in stt_parsed["negated_days"] and b_mem.get("is_tomorrow"):
                for k_clr in ("date", "iso_date", "weekday", "date_label", "spoken_day_date", "is_today", "is_tomorrow"):
                    b_mem.pop(k_clr, None)
        if stt_parsed.get("day"):
            d_obj = stt_parsed["day"]
            b_mem.update({
                "date": d_obj["date"],
                "iso_date": d_obj["iso_date"],
                "weekday": d_obj["weekday"],
                "date_label": d_obj["date_label"],
                "spoken_day_date": d_obj["spoken_day_date"],
                "is_today": bool(d_obj.get("is_today")),
                "is_tomorrow": bool(d_obj.get("is_tomorrow")),
            })
        if stt_parsed.get("time") and stt_parsed["time"].get("status") == "valid":
            t_obj = stt_parsed["time"]
            b_mem.update({
                "time_label": t_obj["time_label"],
                "time_24h": t_obj["time_24h"],
                "spoken_time_natural": t_obj["spoken_time_natural"],
            })

    # Fix B1: Backend safety net if single unfinished word ('మాది.', 'మేము.', 'నాకు.', 'అది.') still reaches turn pipeline
    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
        and re.match(r"^\s*(?:మాది|మాకు|మేము|నాకు|నేను|అది|ఇది|ఆ|ఈ)\s*[.!?।]*\s*$", clean_query)
    ):
        hon_inc = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
        cached_faq_reply = f"హా {hon_inc}, చెప్పండి, నేను వింటున్నాను."
        stage_label = "INCOMPLETE_SPEECH_WAIT"
        response_mode = "short"
        rag_used = False
        general_used = False

    # Fix 2: Line check / confusion ("Hello.", "Hello?", "వినపడుతుందా?") -> confirm audible + rephrase last question
    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
        and _LINE_CHECK_OR_CONFUSED_RE.match(clean_query)
        and not stt_parsed.get("day")
        and not stt_parsed.get("time")
        and not stt_parsed.get("plan")
    ):
        hon_lc = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
        re_q = _strip_extra_honorifics_in_text(
            _rephrase_last_question(
                call_state.get("last_question_asked"),
                call_memory=call_memory,
                profile=profile_obj or {},
                hon=hon_lc,
                language=effective_language,
            ),
            max_keep=0,
        )
        if effective_language == "English":
            cached_faq_reply = f"Yes {hon_lc}, I can hear you. {re_q}"
        elif effective_language == "Hindi":
            cached_faq_reply = f"हाँ {hon_lc}, आवाज़ आ रही है। {re_q}"
        else:
            cached_faq_reply = f"హా {hon_lc}, వినపడుతుంది. {re_q}"
        stage_label = "LINE_CHECK_REPEAT_QUESTION"
        response_mode = "short"
        rag_used = False
        general_used = False

    # Fix 2b: Confused customer ("I can't understand", "ఏం మాట్లాడుతున్నారు?", "అర్థం కాలేదు") -> apologise and simplify cleanly
    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
        and _CONFUSED_CUSTOMER_RE.search(clean_query)
        and not _ANNOYED_CUSTOMER_RE.search(clean_query)
    ):
        hon_cf = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
        if effective_language == "Hindi":
            cached_faq_reply = f"Sorry {hon_cf}, थोड़ा confusion हो गया। आप कौन सा business करते हैं, एक बार बताएंगे?"
        else:
            cached_faq_reply = f"Sorry {hon_cf}, confusion అయింది. మీరు ఏ business చేస్తున్నారో ఒకసారి చెప్తారా?"
        stage_label = "CONFUSED_RECOVERY"
        response_mode = "short"
        rag_used = False
        general_used = False

    # Fix 3: Annoyed / frustrated customer ("చెప్పాను కదా", "నేను ఏం చెప్పాను?", "already చెప్పాను")
    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
        and _ANNOYED_CUSTOMER_RE.search(clean_query)
    ):
        hon_an = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
        b_an = call_memory.setdefault("demo_booking", {})
        rec_time = stt_parsed.get("time") if (stt_parsed.get("time") or {}).get("status") == "valid" else None
        rec_day = stt_parsed.get("day")
        hist_cust_texts = [
            (m.get("content") or "").strip()
            for m in reversed(history or [])
            if str(m.get("role", "")).lower() in {"user", "customer"} and (m.get("content") or "").strip()
        ][:3]
        if rec_time is None or rec_day is None:
            for prev_txt in hist_cust_texts:
                prev_parsed = extract_stt_day_time_plan(prev_txt, honorific=hon_an, language=effective_language)
                if rec_time is None and prev_parsed.get("time") and prev_parsed["time"].get("status") == "valid":
                    rec_time = prev_parsed["time"]
                    b_an.update({
                        "time_label": rec_time["time_label"],
                        "time_24h": rec_time["time_24h"],
                        "spoken_time_natural": rec_time["spoken_time_natural"],
                    })
                if rec_day is None and prev_parsed.get("day"):
                    cand_d = prev_parsed["day"]
                    if not (cand_d.get("is_tomorrow") and "tomorrow" in (stt_parsed.get("negated_days") or [])):
                        rec_day = cand_d
        if rec_time is None and b_an.get("spoken_time_natural"):
            rec_time = {"spoken_time_natural": b_an["spoken_time_natural"]}
        if rec_day is None and b_an.get("spoken_day_date"):
            if not (b_an.get("is_tomorrow") and "tomorrow" in (stt_parsed.get("negated_days") or [])):
                rec_day = {"spoken_day_date": b_an["spoken_day_date"]}

        if rec_time and rec_time.get("spoken_time_natural"):
            sp_t = _te_time_loc(rec_time["spoken_time_natural"])
            if rec_day and rec_day.get("spoken_day_date"):
                cached_faq_reply = f"Sorry {hon_an}, మీరు చెప్పింది miss అయ్యాను. {rec_day['spoken_day_date']} {sp_t}, correct ఆ {hon_an}?"
            else:
                cached_faq_reply = f"Sorry {hon_an}, మీరు చెప్పింది miss అయ్యాను. {sp_t}, correct ఆ {hon_an}? ఏ రోజు call చేయమంటారు?"
        elif (profile_obj or {}).get("business_type"):
            b_slot = _format_business_slot((profile_obj or {}).get("business_type"))
            re_q2 = _rephrase_last_question(
                call_state.get("last_question_asked"),
                call_memory=call_memory,
                profile=profile_obj or {},
                hon=hon_an,
                language=effective_language,
            )
            cached_faq_reply = f"Sorry {hon_an}, మీరు చెప్పింది miss అయ్యాను. మీ {b_slot} గురించి {re_q2}"
        else:
            re_q2 = _rephrase_last_question(
                call_state.get("last_question_asked"),
                call_memory=call_memory,
                profile=profile_obj or {},
                hon=hon_an,
                language=effective_language,
            )
            cached_faq_reply = f"Sorry {hon_an}, మీరు చెప్పింది miss అయ్యాను. {re_q2}"
        stage_label = "ANNOYED_RECOVERY"
        response_mode = "short"
        rag_used = False
        general_used = False

    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and call_memory is not None
        and int(call_memory.get("stage", 6)) >= 2
        and (
            _is_buying_signal(clean_query, call_state=call_state)
            or call_state.get("demo_status") in {"accepted", "booked", "offered"}
            or str(call_memory.get("demo_state") or "idle") != "idle"
            or (int(call_memory.get("stage", 6)) >= 6 and (stt_parsed.get("day") or stt_parsed.get("time")))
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
            call_memory=call_memory,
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
        and (
            (not use_structured_json_turn and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine")))
            or (use_structured_json_turn and len(clean_query.split()) <= 7)
        )
    ):
        price_faq = _match_cached_voice_faq(
            query=clean_query,
            language=effective_language,
            honorific=discovery["honorific"],
            kb_ready=bool(doc_terms),
            profile=profile_obj,
            call_memory=call_memory,
        )
        if price_faq:
            plan_hit = _extract_plan_interest(clean_query, call_state.get("plan_interest"))
            if plan_hit:
                call_state["plan_interest"] = plan_hit
            if call_state.get("purchase_intent") == "none" and any(k in clean_query.lower() for k in ("price", "plan", "cost", "ఎంత", "ధర")):
                call_state["purchase_intent"] = "interested"
            hon_pf = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
            just_got_biz = bool((profile_obj or {}).get("business_type")) and not prev_profile_snap.get("business_type")
            if just_got_biz and effective_language == "Telugu":
                biz_slot_pf = _format_business_slot((profile_obj or {}).get("business_type"))
                trimmed_pf = re.sub(r"^(?:sir|madam|అండి)\s*,?\s*", "", price_faq.strip(), flags=re.IGNORECASE)
                price_faq = f"ఓ, {biz_slot_pf} ఆ {hon_pf}, {trimmed_pf}"
            if (
                call_state.get("demo_status") not in {"accepted", "booked"}
                and str(call_memory.get("demo_state") or "idle") == "idle"
                and (profile_obj or {}).get("business_type")
                and str((profile_obj or {}).get("has_website") or "unknown").lower() not in {"yes", "no"}
                and recent_web_ans not in {"yes", "no"}
                and early_return_question is None
            ):
                if effective_language == "English":
                    early_return_question = f"Do you already have a website{', ' + hon_pf if hon_pf in {'sir', 'madam'} else ''}?"
                else:
                    early_return_question = f"మీకు ఇప్పటికే ఏమైనా website ఉందా {hon_pf}?"
                call_memory["last_goal_label"] = "GOAL_DISCOVER_WEBSITE"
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
            elif (
                call_state.get("demo_status") not in {"accepted", "booked"}
                and str(call_memory.get("demo_state") or "idle") == "idle"
                and (profile_obj or {}).get("business_type")
                and str((profile_obj or {}).get("has_website") or "unknown").lower() not in {"yes", "no"}
            ):
                call_stage = 4
                call_memory["stage"] = 4
            if early_return_question is not None or not early_return_question:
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
                    and not use_structured_json_turn
                    and not (profile_obj or {}).get("business_type")
                    and "?" not in clean_query
                    and not _KB_INQUIRY_CUE_RE.search(clean_query)
                    and len(clean_query.split()) <= 8
                    and route not in {"company_specific", "unknown_company_info", "ai_identity", "human_transfer", "polite_decline", "polite_busy"}
                ):
                    hon_s3 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                    if effective_language == "English":
                        cached_faq_reply = "What kind of business do you run?"
                    else:
                        cached_faq_reply = f"మీరు ఏ business చేస్తున్నారు {hon_s3}?"
                    response_mode = "short"
                    rag_used = False
                    general_used = False
                elif (
                    stage_label == "GOAL_DISCOVER_WEBSITE"
                    and not use_structured_json_turn
                    and stream_gemini_chat is _ORIG_STREAM_GEMINI
                    and "?" not in clean_query
                    and not _KB_INQUIRY_CUE_RE.search(clean_query)
                    and recent_web_ans not in {"yes", "no"}
                    and route not in {"company_specific", "unknown_company_info", "ai_identity", "human_transfer", "polite_decline", "polite_busy"}
                ):
                    hon_s4 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                    biz_lbl_s4 = str((profile_obj or {}).get("business_type") or "")
                    biz_sp_s4 = _format_business_slot(biz_lbl_s4)
                    if effective_language == "English":
                        cached_faq_reply = f"Oh nice, {biz_sp_s4}! Do you already have a website{', ' + hon_s4 if hon_s4 in {'sir', 'madam'} else ''}?"
                    else:
                        react_s4 = _pick_stage4_business_reaction(
                            biz_lbl_s4 or biz_sp_s4,
                            biz_sp_s4,
                            hon=hon_s4,
                            call_memory=call_memory,
                        )
                        cached_faq_reply = f"{react_s4} మీకు ఇప్పటికే ఏమైనా website ఉందా {hon_s4}?"
                    response_mode = "short"
                    rag_used = False
                    general_used = False
                elif (not use_structured_json_turn) and (nw_pitch := _maybe_build_no_website_pitch(
                    profile_obj=profile_obj,
                    discovery=discovery,
                    call_memory=call_memory,
                    clean_query=clean_query,
                    route=route,
                )):
                    cached_faq_reply = nw_pitch
                    response_mode = "explain"
                    rag_used = False
                    general_used = False
                elif (not use_structured_json_turn) and (off_reply := _maybe_build_offline_shop_reply(
                    profile_obj=profile_obj,
                    discovery=discovery,
                    call_memory=call_memory,
                    clean_query=clean_query,
                    language=effective_language,
                    route=route,
                )):
                    cached_faq_reply = off_reply
                    stage_label = "GOAL_OFFLINE_SHOP_EXPLAINED"
                    response_mode = "explain"
                    rag_used = False
                    general_used = False
                elif (
                    call_stage == 5
                    and stage_label == "GOAL_DISCOVER_PROBLEM"
                    and not use_structured_json_turn
                    and len(clean_query.split()) >= 4
                    and "?" not in clean_query
                    and not _KB_INQUIRY_CUE_RE.search(clean_query)
                    and not call_memory.get("used_mid_story_prompt")
                ):
                    call_memory["used_mid_story_prompt"] = True
                    hon_s5 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                    if effective_language == "English":
                        cached_faq_reply = f"Got it, {hon_s5}. How many daily orders do you usually get?"
                    else:
                        cached_faq_reply = f"అలాగా {hon_s5}, రోజుకి సుమారు ఎన్ని orders వస్తుంటాయి {hon_s5}?"
                    response_mode = "short"
                    rag_used = False
                    general_used = False
                elif (
                    call_stage == 6
                    and stage_label == "STAGE_6_FREE_CONVERSATION"
                    and not use_structured_json_turn
                    and "?" not in clean_query
                    and not _KB_INQUIRY_CUE_RE.search(clean_query)
                    and bool((profile_obj or {}).get("main_problem"))
                    and not call_memory.get("used_empathy_micro")
                    and not _DEMO_EXPLICIT_ASK_RE.search(clean_query)
                ):
                    call_memory["used_empathy_micro"] = True
                    hon_s6 = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
                    if effective_language == "English":
                        cached_faq_reply = f"I understand, {hon_s6}. With your own website, you can view all orders and sales on one screen on your phone."
                    elif effective_language == "Hindi":
                        cached_faq_reply = f"मैं समझता हूं {hon_s6}, website से phone की एक ही screen पर सारे orders और sales दिख जाते हैं।"
                    else:
                        cached_faq_reply = f"అవును {hon_s6}, కష్టమే. Website ఉంటే మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు {hon_s6}."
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
        elif (
            (profile_obj or {}).get("business_type")
            and str((profile_obj or {}).get("has_website") or "unknown").lower() not in {"yes", "no"}
            and not is_short_ack
            and "?" not in clean_query
            and not _KB_INQUIRY_CUE_RE.search(clean_query)
            and route in {"discovery_reply", "general_knowledge"}
            and call_state.get("demo_status") == "not_offered"
            and not _is_buying_signal(clean_query, call_state=call_state)
        ):
            call_stage, stage_label, goal_directive = _resolve_next_sales_goal(
                profile_obj or {}, call_memory, clean_query, discovery["honorific"]
            )
            call_memory["stage"] = call_stage
            call_memory["last_goal_label"] = stage_label
            response_mode = "short"
            is_short_ack = False
        elif (off_reply_s6 := _maybe_build_offline_shop_reply(
            profile_obj=profile_obj,
            discovery=discovery,
            call_memory=call_memory,
            clean_query=clean_query,
            language=effective_language,
            route=route,
        )) and not cached_faq_reply:
            cached_faq_reply = off_reply_s6
            stage_label = "GOAL_OFFLINE_SHOP_EXPLAINED"
            response_mode = "explain"
            rag_used = False
            general_used = False
        elif (
            not use_structured_json_turn
            and not cached_faq_reply
            and (profile_obj or {}).get("orders_per_day")
            and not prev_profile_snap.get("orders_per_day")
            and len(clean_query.split()) <= 6
            and "?" not in clean_query
            and not _KB_INQUIRY_CUE_RE.search(clean_query)
            and route in {"discovery_reply", "general_knowledge"}
            and stream_gemini_chat is _ORIG_STREAM_GEMINI
        ):
            hon_o = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
            ord_v = str((profile_obj or {}).get("orders_per_day") or "")
            biz_sp_o = _format_business_slot((profile_obj or {}).get("business_type"))
            if effective_language == "English":
                en_oh = f", {hon_o}" if hon_o in {"sir", "madam"} else ""
                cached_faq_reply = (
                    f"Got it{en_oh}, {ord_v} orders a day is a solid volume! "
                    f"Seeing all orders on one screen will save you a lot of time. Should I show a quick free demo for your {biz_sp_o}?"
                )
            else:
                cached_faq_reply = (
                    f"అవునా {hon_o}, రోజుకి {ord_v} orders అంటే బాగుంది! "
                    f"మీ phone లోనే ఒకే screen లో orders అన్నీ చూస్తే చాలా time ఆదా అవుతుంది. మీ {biz_sp_o} కి ఎలా పనిచేస్తుందో ఒకసారి free demo చూపించమంటారా {hon_o}?"
                )
            if call_state.get("demo_status") == "not_offered":
                call_memory["demo_offered"] = True
                call_memory["demo_state"] = "offered"
                call_state["demo_status"] = "offered"
            stage_label = "GOAL_ORDERS_ACK_OFFER_DEMO"
            response_mode = "short"
            rag_used = False
            general_used = False
        elif not use_structured_json_turn and not is_short_ack and route in {"company_specific", "follow_up_company", "mixed", "discovery_reply"}:
            nw_pitch_s6 = _maybe_build_no_website_pitch(
                profile_obj=profile_obj,
                discovery=discovery,
                call_memory=call_memory,
                clean_query=clean_query,
                route=route,
            )
            if nw_pitch_s6 and not cached_faq_reply:
                cached_faq_reply = nw_pitch_s6
                response_mode = "explain"
                rag_used = False
                general_used = False
            else:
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
                        cached_faq_reply = f"I understand, {hon_s6}. With your own website, you can view all orders and sales on one screen on your phone."
                    else:
                        cached_faq_reply = f"అవును {hon_s6}, కష్టమే. Website ఉంటే మీ phone లోనే ఒక screen లో orders, sales అన్నీ చూడొచ్చు {hon_s6}."
                    call_memory["features_explained_count"] = int(call_memory.get("features_explained_count", 0)) + 1
                    rag_used = False
                    general_used = False

    # Guard 4: Answer must fit the question (skipped in live structured JSON mode where the LLM handles natural answers + extraction)
    if (
        not use_structured_json_turn
        and channel in {"telephone", "web"}
        and call_memory is not None
        and (stream_gemini_chat is _ORIG_STREAM_GEMINI or call_memory.get("force_stage_machine"))
        and early_return_question is None
        and not stage_call_ended
        and not is_halluc_turn
        and not is_short_ack
        and "?" not in clean_query
        and not _KB_INQUIRY_CUE_RE.search(clean_query)
        and not _is_buying_signal(clean_query, call_state=call_state)
        and route not in {"polite_decline", "polite_busy", "ai_identity", "human_transfer", "greeting", "company_specific", "follow_up_company", "mixed", "unknown_company_info"}
        and (not cached_faq_reply or (prev_last_q and cached_faq_reply.strip().lower() == prev_last_q.strip().lower()))
    ):
        prev_q_low = prev_last_q.lower()
        q_low_in = clean_query.lower()
        unanswered_slot = None
        if (prev_goal_lbl in {"STAGE_3_BUSINESS", "GOAL_DISCOVER_BUSINESS"} or "business" in prev_q_low or "అమ్ముతారు" in prev_q_low) and not (profile_obj or {}).get("business_type"):
            unanswered_slot = "business"
        elif (prev_goal_lbl == "GOAL_DISCOVER_WEBSITE" or "website" in prev_q_low) and str((profile_obj or {}).get("has_website") or "unknown").lower() not in {"yes", "no"} and "website" not in q_low_in and "వెబ్" not in q_low_in:
            unanswered_slot = "website"
        elif (prev_goal_lbl in {"GOAL_DISCOVER_CHANNELS", "GOAL_DISCOVER_PROBLEM"} or "orders" in prev_q_low) and not (
            (profile_obj or {}).get("orders_per_day")
            or ((profile_obj or {}).get("sales_channels") != prev_profile_snap.get("sales_channels"))
            or ((profile_obj or {}).get("main_problem") != prev_profile_snap.get("main_problem"))
            or any(k in q_low_in for k in ("order", "whatsapp", "instagram", "shop", "offline", "delivery", "customer", "stock", "time", "ఆర్డర్", "షాప్"))
        ):
            unanswered_slot = "orders"
        elif prev_demo_st in {"step_day", "step_time", "step_exact_time"} and not stt_parsed.get("day") and not stt_parsed.get("time") and not _BOOKING_YES_RE.search(clean_query):
            unanswered_slot = "time"
        elif prev_demo_st == "step_ask_name" and ((profile_obj or {}).get("name") == prev_profile_snap.get("name")) and not _BOOKING_YES_RE.search(clean_query):
            unanswered_slot = "name"

        if unanswered_slot is not None:
            hon_fit = discovery["honorific"] if discovery["honorific"] in {"sir", "madam", "అండి"} else "sir"
            cached_faq_reply = _rephrase_last_question(
                prev_last_q,
                call_memory=call_memory,
                profile=profile_obj or {},
                hon=hon_fit,
                language=effective_language,
            )
            stage_label = f"REASK_{unanswered_slot.upper()}"
            response_mode = "short"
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
            else:
                cached_faq_reply = f"Super {hon_c}! మీరు ఏ business చేస్తున్నారు?"

    if (
        not cached_faq_reply
        and channel in {"telephone", "web"}
        and (
            nw_cached := _maybe_pick_cached_no_website_variant(
                profile_obj=profile_obj,
                prev_has_website=prev_profile_snap.get("has_website"),
                call_memory=call_memory,
                clean_query=clean_query,
                prev_last_q=prev_last_q,
                effective_language=effective_language,
                route=route,
                early_return_question=early_return_question,
                stage_call_ended=stage_call_ended,
            )
        )
    ):
        cached_faq_reply = nw_cached
        stage_label = "GOAL_NO_WEBSITE_CACHED"
        response_mode = "short"
        rag_used = False
        general_used = False

    # Single unified LLM call owns fact extraction + reply together; background second-LLM extractor disabled.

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

    # discovery & cached_faq_reply already resolved above before optional RAG lookup
    discovery_guidance = ""
    if profile_obj is not None and (goal_directive or call_stage >= 3):
        profile_for_prompt = dict(profile_obj)
        if profile_for_prompt.get("business_type"):
            profile_for_prompt["business_type"] = _format_business_slot(profile_for_prompt.get("business_type"))
        profile_json = json.dumps(profile_for_prompt, ensure_ascii=False)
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

    if (
        channel in {"telephone", "web"}
        and not cached_faq_reply
        and call_state.get("demo_status") not in {"accepted", "booked", "declined"}
    ):
        sm_pre = _compute_pending_sales_moments(
            profile_obj, call_memory, clean_query, single_priority=True, advance_deferred_age=True
        )
        sm_hint = _build_sales_moment_prompt_instruction(
            sm_pre, _format_business_slot((profile_obj or {}).get("business_type"))
        )
        if sm_hint:
            discovery_guidance = f"{discovery_guidance}\n{sm_hint}".strip()

    if channel in {"telephone", "web"} and not cached_faq_reply and profile_obj is not None:
        mentioned_chs_now = []
        q_ch_low = clean_query.lower()
        if (str(profile_obj.get("has_website") or "").lower() == "yes" or "website" in q_ch_low or "వెబ్" in q_ch_low) and not _PURE_NO_WEBSITE_NEG_RE.search(clean_query):
            mentioned_chs_now.append("website")
        if any(k in q_ch_low for k in ("offline", "shop", "షాపు", "షాప్", "దుకాణం")):
            mentioned_chs_now.append("offline shop")
        if "whatsapp" in q_ch_low or "వాట్సాప్" in q_ch_low:
            mentioned_chs_now.append("WhatsApp")
        if "instagram" in q_ch_low or "insta" in q_ch_low or "ఇన్‌స్టా" in q_ch_low:
            mentioned_chs_now.append("Instagram")
        if len(mentioned_chs_now) >= 2:
            chs_list_str = ", ".join(mentioned_chs_now)
            discovery_guidance = (
                f"{discovery_guidance}\n"
                f"MULTI-CHANNEL RULE (IMPORTANT): Customer just mentioned multiple selling channels ({chs_list_str}). "
                f"First acknowledge all of them briefly in ONE short reaction clause, then focus on ONE single main MyShopzzy sales point "
                f"(putting online store, offline shop bills, and stock/orders together on one screen without juggling channels). Never pitch every channel separately."
            ).strip()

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
        structured_json_turn=use_structured_json_turn,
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
        "llm_query": llm_query,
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
        "customer_profile_ref": profile_obj,
        "raw_history": history,
        "call_state": dict(call_state),
        "crm_patch": stage_crm_patch,
        "call_ended": stage_call_ended,
        "early_return_question": early_return_question,
        "structured_json_turn": use_structured_json_turn,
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
        if active_lang == "Telugu":
            return _sanitize_voice_text_rules(f"మా వివరాల ప్రకారం, {content}", honorific=honorific, language="Telugu")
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
        fallback_model = (getattr(settings, "FALLBACK_GEMINI_MODEL", None) or "").strip()
        models_to_try = [model_name] + ([fallback_model] if fallback_model and fallback_model != model_name else [])
        token_cap = min(max_tokens_override, app_settings.max_tokens) if max_tokens_override else app_settings.max_tokens
        voice_timeout = min(float(settings.GEMINI_TIMEOUT_SECONDS), 30.0 if os.getenv("LIVE_LLM_TESTS") == "1" else 12.0) if channel in {"telephone", "web"} else None
        used_model_name = model_name
        last_gem_exc: Optional[GeminiServiceError] = None
        answer = ""
        for m_idx, candidate_model in enumerate(models_to_try):
            used_model_name = candidate_model
            try:
                answer = await generate_gemini_chat(
                    system_prompt=ctx["system_prompt"],
                    context_text=ctx["context_text"],
                    history=ctx["compact_history"],
                    query=ctx["clean_query"],
                    temperature=app_settings.temperature,
                    max_tokens=token_cap,
                    model_override=candidate_model,
                    timeout_seconds=voice_timeout,
                )
                last_gem_exc = None
                break
            except GeminiServiceError as exc:
                last_gem_exc = exc
                can_fallback = (
                    m_idx == 0
                    and len(models_to_try) > 1
                    and (
                        getattr(exc, "retryable", False)
                        or getattr(exc, "status_code", None) in {429, 500, 502, 503, 504}
                    )
                )
                if can_fallback:
                    logger.warning(
                        "GEMINI_FALLBACK_MODEL_SWITCH ts=%s primary_model=%s fallback_model=%s status=%s code=%s",
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        candidate_model,
                        models_to_try[1],
                        getattr(exc, "status_code", None),
                        exc.code,
                    )
                    continue
                break
        if last_gem_exc is not None:
            exc = last_gem_exc
            raise VoiceOrchestratorError(
                code=exc.code,
                message=exc.message,
                status_code=getattr(exc, "status_code", None),
                request_id=getattr(exc, "request_id", None),
                model=getattr(exc, "model", None) or used_model_name,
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
        model_name = used_model_name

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
                max_sentences=3 if (has_ret_q and ctx.get("stage_label") == "STAGE_6_PRICE_ANSWER") else (2 if has_ret_q else 4),
                word_cap=62 if (has_ret_q and ctx.get("stage_label") == "STAGE_6_PRICE_ANSWER") else (45 if has_ret_q else 65),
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
            cached_faq = collapse_double_reactions_and_honorifics(
                enforce_human_honorific_pacing(
                    cached_faq,
                    call_memory=call_memory,
                    allow_frequency_trim=False,
                    stage_label=ctx.get("stage_label"),
                ),
                max_honorifics=1,
            )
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
                else (52 if (response_mode == "micro" or is_short_ack) else 84)
            )
            token_cap = min(max_tokens_override, mode_token_cap) if max_tokens_override else mode_token_cap
        else:
            token_cap = (
                min(max_tokens_override, app_settings.max_tokens)
                if max_tokens_override
                else app_settings.max_tokens
            )
        is_json_turn = bool(ctx.get("structured_json_turn"))
        llm_token_cap = token_cap + (120 if is_json_turn else 0)
        voice_temp = (
            max(0.5, min(0.68, float(app_settings.temperature)))
            if channel in {"web", "telephone"}
            else app_settings.temperature
        )
        is_micro = response_mode == "micro" or is_short_ack
        max_sents = 1 if is_micro else (2 if ctx["language"] == "English" else (4 if response_mode == "explain" else 2))
        llm_sent_budget = max(1, max_sents - 1) if ctx.get("early_return_question") else max_sents
        active_cap = (
            28
            if ctx.get("early_return_question")
            else (14 if is_micro else (52 if response_mode == "explain" else 28))
        )
        max_audio_s = 5.5 if is_micro else (12.5 if response_mode == "short" else 16.0)
        voice_timeout = (
            min(float(settings.GEMINI_TIMEOUT_SECONDS), 30.0 if os.getenv("LIVE_LLM_TESTS") == "1" else 6.0)
            if channel in {"telephone", "web"}
            else None
        )
        emitted_len = 0
        next_sent_to_emit = 0
        raw_so_far = ""
        raw_json_stream = ""
        json_facts_applied = False
        reply_val_cursor = -1
        reply_str_closed = False
        reply_streaming_done = False
        sm_emitted_early = False
        json_escape_pending = False
        json_unicode_buf: Optional[str] = None
        hold_for_sales_moment = False
        active_sales_moments = _compute_pending_sales_moments(
            ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
            call_memory,
            ctx["clean_query"],
        )
        if any(active_sales_moments.values()):
            hold_for_sales_moment = True
            llm_sent_budget = min(max(llm_sent_budget, 3), 3)
            active_cap = max(active_cap, 55)
            max_audio_s = max(max_audio_s, 15.0)
        non_myshopzzy_doc = bool(ctx.get("matches")) and not any(
            "myshopzzy" in str(m.get("document_name") or "").lower()
            for m in ctx["matches"]
        )
        conv_digits = (
            ctx.get("intent_route") not in {"general_knowledge", "follow_up_general"}
            and not non_myshopzzy_doc
        )

        def _clean_sentence_piece(raw_piece: str) -> str:
            c_txt = _strip_generic_followups(
                raw_piece,
                allow_closing=bool(ctx.get("allow_closing_question")),
            )
            c_txt = _sanitize_voice_text_rules(
                c_txt,
                honorific=ctx.get("honorific", "sir"),
                language=ctx["language"],
                convert_all_digits=conv_digits,
            )
            if ctx["language"] == "English":
                c_txt = _strip_english_call_centre_cliches(c_txt)
            return _repair_broken_telugu(c_txt)

        def _append_sanitized_segment(seg_text: str) -> Optional[str]:
            if not seg_text:
                return None
            seg_text = _filter_duplicate_or_invalid_reply_sentence(
                seg_text,
                profile=ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                call_memory=call_memory,
                call_state=((call_memory or {}).get("call_state") or ctx.get("call_state")),
                history=ctx.get("raw_history") or ctx.get("compact_history"),
                clean_query=ctx["clean_query"],
                hon=ctx.get("honorific", "sir"),
            )
            if not seg_text:
                return None
            if ctx.get("stage_label") == "GOAL_DISCOVER_WEBSITE":
                p_obj_guard = (call_memory or {}).get("customer_profile") or ctx.get("customer_profile") or {}
                cust_chs_low = [str(c).lower() for c in (p_obj_guard.get("sales_channels") or [])]
                if "instagram" not in cust_chs_low and "whatsapp" not in cust_chs_low and "instagram" not in ctx["clean_query"].lower() and "whatsapp" not in ctx["clean_query"].lower():
                    seg_text = re.sub(
                        r"[^.!?।]*(?:instagram|whatsapp|ఇన్‌స్టా|వాట్సాప్|demo\s*చూపి|arrange\s*చేయమంటారా)[^.!?।]*[.!?।]?\s*",
                        " ",
                        seg_text,
                        flags=re.IGNORECASE,
                    ).strip()
                if not seg_text:
                    return None
            seg_text = remove_repeated_turn_phrases(
                seg_text,
                call_memory,
                filler_played=False,
                allow_closing=bool(ctx.get("allow_closing_question")),
                preserve_suffix=ctx.get("early_return_question"),
            )
            if not seg_text:
                return None
            seg_text = enforce_human_honorific_pacing(
                seg_text,
                call_memory=call_memory,
                allow_frequency_trim=True,
                stage_label=ctx.get("stage_label"),
            )
            if ctx["language"] == "English" and re.search(r"[\u0C00-\u0C7F]", seg_text):
                return None
            if chunks:
                joined_so_far = "".join(chunks).strip()
                if _REACTION_EXTRACT_RE.match(joined_so_far):
                    if _REACTION_SENTENCE_ONLY_RE.match(seg_text):
                        return None
                    if _REACTION_EXTRACT_RE.match(seg_text):
                        seg_text = strip_leading_reaction(seg_text)
                if re.search(r"\b(?:sir|madam)\b|(?<![\u0C00-\u0C7F])అండి(?![\u0C00-\u0C7F])", joined_so_far, re.IGNORECASE):
                    seg_text = _strip_extra_honorifics_in_text(seg_text, max_keep=0)
            if not seg_text:
                return None
            if chunks:
                seg_words = len((" ".join(chunks) + " " + seg_text).split())
                if seg_words > active_cap + 2 or _estimate_speech_seconds(" ".join(chunks) + " " + seg_text) > max_audio_s:
                    return None
                return " " + seg_text.lstrip()
            return seg_text

        _REPLY_KEY_RE = re.compile(r'"reply_text"\s*:\s*"')
        _EXTRACTED_KEY_RE = re.compile(r'"extracted_facts"\s*:')

        def _try_open_reply_and_prefix_facts() -> None:
            nonlocal json_facts_applied, reply_val_cursor, active_sales_moments, hold_for_sales_moment
            if reply_val_cursor >= 0:
                return
            m_rk = _REPLY_KEY_RE.search(raw_json_stream)
            if not m_rk:
                return
            m_ef = _EXTRACTED_KEY_RE.search(raw_json_stream)
            if m_ef and m_ef.start() < m_rk.start() and not json_facts_applied:
                prefix_raw = raw_json_stream[: m_rk.start()].rstrip(" ,\t\r\n") + "}"
                try:
                    parsed_pref = json.loads(prefix_raw)
                except Exception:
                    parsed_pref = None
                if isinstance(parsed_pref, dict):
                    _validate_and_apply_turn_extracted_facts(
                        parsed_pref.get("extracted_facts"),
                        ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                        call_memory,
                        clean_query=ctx["clean_query"],
                        history=ctx.get("raw_history") or ctx.get("compact_history"),
                    )
                    if not any(active_sales_moments.values()):
                        active_sales_moments = _compute_pending_sales_moments(
                            ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                            call_memory,
                            ctx["clean_query"],
                            single_priority=True,
                        )
                    if any(active_sales_moments.values()):
                        hold_for_sales_moment = True
                    json_facts_applied = True
            reply_val_cursor = m_rk.end()

        def _consume_reply_json_chars() -> str:
            nonlocal reply_val_cursor, reply_str_closed, json_escape_pending, json_unicode_buf
            if reply_val_cursor < 0 or reply_str_closed:
                return ""
            out_chars: List[str] = []
            while reply_val_cursor < len(raw_json_stream):
                ch = raw_json_stream[reply_val_cursor]
                reply_val_cursor += 1
                if json_unicode_buf is not None:
                    json_unicode_buf += ch
                    if len(json_unicode_buf) == 4:
                        try:
                            out_chars.append(chr(int(json_unicode_buf, 16)))
                        except Exception:
                            pass
                        json_unicode_buf = None
                    continue
                if json_escape_pending:
                    json_escape_pending = False
                    if ch == "n":
                        out_chars.append(" ")
                    elif ch == "t":
                        out_chars.append(" ")
                    elif ch == "u":
                        json_unicode_buf = ""
                    elif ch in {'"', "\\", "/"}:
                        out_chars.append(ch)
                    else:
                        out_chars.append(ch)
                    continue
                if ch == "\\":
                    json_escape_pending = True
                    continue
                if ch == '"':
                    reply_str_closed = True
                    break
                out_chars.append(ch)
            return "".join(out_chars)

        fallback_model = (getattr(settings, "FALLBACK_GEMINI_MODEL", None) or "").strip()
        stream_models_to_try = [model_name] + (
            [fallback_model] if fallback_model and fallback_model != model_name else []
        )
        used_model_name = model_name
        last_stream_exc: Optional[GeminiServiceError] = None
        for m_idx, candidate_model in enumerate(stream_models_to_try):
            used_model_name = candidate_model
            stream_kwargs: Dict[str, Any] = {
                "system_prompt": ctx["system_prompt"],
                "context_text": ctx["context_text"],
                "history": ctx["compact_history"],
                "query": ctx.get("llm_query") or ctx["clean_query"],
                "temperature": voice_temp,
                "max_tokens": llm_token_cap,
                "model_override": candidate_model,
                "timeout_seconds": voice_timeout,
                "response_mime_type": "application/json" if is_json_turn else None,
            }
            if (
                stream_gemini_chat is _ORIG_STREAM_GEMINI
                and channel in {"telephone", "web"}
                and os.getenv("LIVE_LLM_TESTS") != "1"
            ):
                stream_kwargs["parallel_fallback_model"] = fallback_model if m_idx == 0 else ""
                stream_kwargs["parallel_fallback_seconds"] = 2.0
                stream_kwargs["overall_first_token_timeout_seconds"] = max(1.0, 6.0 - (time.perf_counter() - t_llm))
            try:
                async for delta in stream_gemini_chat(**stream_kwargs):
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - t_llm) * 1000.0, 1)
                    if is_json_turn:
                        raw_json_stream += delta
                        _try_open_reply_and_prefix_facts()
                        decoded_delta = _consume_reply_json_chars()
                        if not decoded_delta and not (reply_str_closed and hold_for_sales_moment and not sm_emitted_early and not chunks):
                            continue
                        raw_so_far += decoded_delta
                    else:
                        raw_so_far += delta
                    if channel not in {"web", "telephone"}:
                        chunks.append(delta)
                        yield {"event": "delta", "text": delta}
                        continue
                    if reply_streaming_done:
                        continue
                    if hold_for_sales_moment:
                        if is_json_turn and reply_str_closed and any(active_sales_moments.values()) and not sm_emitted_early and not chunks:
                            sm_emitted_early = True
                            base_early_sents: List[str] = []
                            for bs in re.split(r"(?<=[.!?।])\s+", _clean_sentence_piece(raw_so_far.strip())):
                                kept_bs = _filter_duplicate_or_invalid_reply_sentence(
                                    bs,
                                    profile=ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                                    call_memory=call_memory,
                                    call_state=((call_memory or {}).get("call_state") or ctx.get("call_state")),
                                    history=ctx.get("raw_history") or ctx.get("compact_history"),
                                    clean_query=ctx["clean_query"],
                                    hon=ctx.get("honorific", "sir"),
                                )
                                if kept_bs:
                                    base_early_sents.append(kept_bs)
                            enforced_early = _enforce_mandatory_sales_moments(
                                " ".join(base_early_sents),
                                moments=active_sales_moments,
                                profile=ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                                call_memory=call_memory,
                                hon=ctx.get("honorific", "sir"),
                                language=ctx["language"],
                            )
                            if enforced_early:
                                for sm_sent in [s.strip() for s in re.split(r"(?<=[.!?।])\s+", enforced_early) if s.strip()][:3]:
                                    piece = (" " + sm_sent) if chunks else sm_sent
                                    chunks.append(piece)
                                    yield {"event": "delta", "text": piece}
                                emitted_len = len(raw_so_far)
                            reply_streaming_done = True
                        continue

                    complete_sents = list(re.finditer(r"(?<!\d)(?<!\.\.)(?:(?:\.(?!\.))|[!?।])(?=\s|$)", raw_so_far))
                    stop_streaming_llm = False
                    while next_sent_to_emit < len(complete_sents) and len(chunks) < llm_sent_budget:
                        s_end = complete_sents[next_sent_to_emit].end()
                        part = raw_so_far[emitted_len:s_end]
                        emitted_len = s_end
                        next_sent_to_emit += 1
                        cleaned_part = _clean_sentence_piece(part)
                        accepted = _append_sanitized_segment(cleaned_part)
                        if accepted is None:
                            if chunks:
                                stop_streaming_llm = True
                                break
                            continue
                        chunks.append(accepted)
                        yield {"event": "delta", "text": accepted}
                    if len(chunks) >= llm_sent_budget or stop_streaming_llm:
                        reply_streaming_done = True
                        if not is_json_turn:
                            break
                    elif len(chunks) == 0 and (len(raw_so_far.split()) > active_cap + 6 or _estimate_speech_seconds(raw_so_far) > max_audio_s + 2.5):
                        reply_streaming_done = True
                        if not is_json_turn:
                            break
                last_stream_exc = None
                break
            except GeminiServiceError as exc:
                last_stream_exc = exc
                already_raced_parallel = (
                    stream_gemini_chat is _ORIG_STREAM_GEMINI
                    and m_idx == 0
                    and (time.perf_counter() - t_llm) >= 4.8
                )
                can_fallback = (
                    m_idx == 0
                    and len(stream_models_to_try) > 1
                    and len(chunks) == 0
                    and not already_raced_parallel
                    and (
                        getattr(exc, "retryable", False)
                        or getattr(exc, "status_code", None) in {429, 500, 502, 503, 504}
                    )
                )
                if can_fallback:
                    logger.warning(
                        "GEMINI_FALLBACK_MODEL_SWITCH ts=%s primary_model=%s fallback_model=%s status=%s code=%s",
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        candidate_model,
                        stream_models_to_try[1],
                        getattr(exc, "status_code", None),
                        exc.code,
                    )
                    raw_so_far = ""
                    emitted_len = 0
                    next_sent_to_emit = 0
                    raw_json_stream = ""
                    json_facts_applied = False
                    reply_val_cursor = -1
                    reply_str_closed = False
                    reply_streaming_done = False
                    sm_emitted_early = False
                    json_escape_pending = False
                    json_unicode_buf = None
                    continue
                break
        if last_stream_exc is not None:
            exc = last_stream_exc
            raise VoiceOrchestratorError(
                code=exc.code,
                message=exc.message,
                status_code=getattr(exc, "status_code", None),
                request_id=getattr(exc, "request_id", None),
                model=getattr(exc, "model", None) or used_model_name,
                failure_reason=getattr(exc, "failure_reason", None),
                latency_ms=getattr(exc, "latency_ms", None) or round((time.perf_counter() - t_llm) * 1000.0, 1),
                fallback_text=build_gemini_unavailable_fallback(
                    language=ctx["language"],
                    honorific=ctx.get("honorific", "sir"),
                    code=exc.code,
                    call_state=ctx.get("call_state"),
                    consecutive_failures=int(((call_memory or {}).get("gemini_consecutive_failures", 0)) + 1),
                ),
                language=ctx["language"],
            ) from exc
        model_name = used_model_name

        if channel in {"telephone", "web"}:
            if is_json_turn and raw_json_stream.strip():
                try:
                    cleaned_json = raw_json_stream.strip()
                    if cleaned_json.startswith("```"):
                        cleaned_json = cleaned_json.strip("`").lstrip("json").strip()
                    full_parsed = json.loads(cleaned_json)
                    if isinstance(full_parsed, dict):
                        if not json_facts_applied:
                            _validate_and_apply_turn_extracted_facts(
                                full_parsed.get("extracted_facts"),
                                ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                                call_memory,
                                clean_query=ctx["clean_query"],
                                history=ctx.get("raw_history") or ctx.get("compact_history"),
                            )
                            json_facts_applied = True
                        if not raw_so_far.strip() and full_parsed.get("reply_text"):
                            raw_so_far = str(full_parsed.get("reply_text") or "").strip()
                except Exception:
                    pass
            final_moments = _compute_pending_sales_moments(
                ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                call_memory,
                ctx["clean_query"],
                single_priority=True,
            )
            if any(final_moments.values()) or hold_for_sales_moment:
                if not any(active_sales_moments.values()):
                    active_sales_moments = dict(final_moments)
                if not chunks and any(active_sales_moments.values()):
                    base_reply_sm = raw_so_far.strip()
                    clean_base_sents: List[str] = []
                    for bs in re.split(r"(?<=[.!?।])\s+", _clean_sentence_piece(base_reply_sm)):
                        kept_bs = _filter_duplicate_or_invalid_reply_sentence(
                            bs,
                            profile=ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                            call_memory=call_memory,
                            call_state=((call_memory or {}).get("call_state") or ctx.get("call_state")),
                            history=ctx.get("raw_history") or ctx.get("compact_history"),
                            clean_query=ctx["clean_query"],
                            hon=ctx.get("honorific", "sir"),
                        )
                        if kept_bs:
                            clean_base_sents.append(kept_bs)
                    enforced_sm = _enforce_mandatory_sales_moments(
                        " ".join(clean_base_sents),
                        moments=active_sales_moments,
                        profile=ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                        call_memory=call_memory,
                        hon=ctx.get("honorific", "sir"),
                        language=ctx["language"],
                    )
                    if enforced_sm:
                        enforced_sm = collapse_double_reactions_and_honorifics(enforced_sm, max_honorifics=1)
                        sm_sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", enforced_sm) if s.strip()][:3]
                        for sm_sent in sm_sents:
                            joined_now = "".join(chunks).strip()
                            if joined_now and re.search(r"\b(?:sir|madam)\b|(?<![\u0C00-\u0C7F])అండి(?![\u0C00-\u0C7F])", joined_now, re.IGNORECASE):
                                sm_sent = _strip_extra_honorifics_in_text(sm_sent, max_keep=0)
                            if not sm_sent:
                                continue
                            piece = (" " + sm_sent) if chunks else sm_sent
                            chunks.append(piece)
                            yield {"event": "delta", "text": piece}
                        emitted_len = len(raw_so_far)

            if emitted_len < len(raw_so_far) and len(chunks) < llm_sent_budget:
                raw_tail = raw_so_far[emitted_len:].strip()
                if raw_tail:
                    if not raw_tail.endswith((".", "!", "?", "।")):
                        last_p = max(raw_tail.rfind("."), raw_tail.rfind("?"), raw_tail.rfind("!"), raw_tail.rfind("।"))
                        if last_p >= max(8, len(raw_tail) // 3):
                            raw_tail = raw_tail[: last_p + 1].strip()
                    cleaned_tail = _clean_sentence_piece(raw_tail)
                    accepted_tail = _append_sanitized_segment(cleaned_tail)
                    if accepted_tail:
                        chunks.append(accepted_tail)
                        yield {"event": "delta", "text": accepted_tail}

            if (not chunks) and raw_so_far.strip():
                fallback_body = _enforce_voice_turn_length(
                    raw_so_far.strip(),
                    language=ctx["language"],
                    honorific=ctx.get("honorific", "sir"),
                    max_sentences=llm_sent_budget,
                    word_cap=active_cap,
                    allow_closing=bool(ctx.get("allow_closing_question")),
                    max_audio_seconds=max_audio_s,
                    convert_all_digits=conv_digits,
                )
                fallback_body = _repair_broken_telugu(fallback_body)
                fb_sents = [
                    kept
                    for fb_s in re.split(r"(?<=[.!?।])\s+", fallback_body)
                    if (kept := _filter_duplicate_or_invalid_reply_sentence(
                        fb_s,
                        profile=ctx.get("customer_profile_ref") or ((call_memory or {}).get("customer_profile")),
                        call_memory=call_memory,
                        call_state=((call_memory or {}).get("call_state") or ctx.get("call_state")),
                        history=ctx.get("raw_history") or ctx.get("compact_history"),
                        clean_query=ctx["clean_query"],
                        hon=ctx.get("honorific", "sir"),
                    ))
                ]
                fallback_body = " ".join(
                    s for s in fb_sents
                    if not (ctx["language"] == "English" and re.search(r"[\u0C00-\u0C7F]", s))
                ).strip()
                if not fallback_body and ctx["language"] == "English":
                    q_eng_low = ctx["clean_query"].lower()
                    en_hon_fb = ctx.get("honorific", "sir") if ctx.get("honorific", "sir") in {"sir", "madam"} else "sir"
                    if any(k in q_eng_low for k in ("price", "cost", "expensive", "doubt", "ज्यादा", "महंगा", "कीमत")):
                        fallback_body = (
                            f"Fair point, {en_hon_fb}. Pro is just one thousand nine hundred ninety-nine rupees a year — less than six rupees a day."
                        )
                    else:
                        fallback_body = f"Sure, {en_hon_fb}. What details would help most for your online store?"
                if not fallback_body and call_memory is not None:
                    prof_now = ctx.get("customer_profile_ref") or (call_memory.get("customer_profile") or {})
                    _, _, next_hint = _resolve_next_sales_goal(
                        prof_now,
                        call_memory,
                        ctx["clean_query"],
                        ctx.get("honorific", "sir"),
                    )
                    fallback_body = _rephrase_last_question(
                        None,
                        call_memory=call_memory,
                        profile=prof_now,
                        hon=ctx.get("honorific", "sir"),
                        language=ctx["language"],
                    )
                if fallback_body:
                    fallback_body = collapse_double_reactions_and_honorifics(fallback_body, max_honorifics=1)
                    chunks.append(fallback_body)
                    yield {"event": "delta", "text": fallback_body}

            full_text = "".join(chunks).strip()
            if ctx.get("early_return_question"):
                ret_q = _sanitize_voice_text_rules(
                    str(ctx["early_return_question"]).strip(),
                    honorific=ctx.get("honorific", "sir"),
                    language=ctx["language"],
                    convert_all_digits=conv_digits,
                )
                if full_text and re.search(r"\b(?:sir|madam)\b|(?<![\u0C00-\u0C7F])అండి(?![\u0C00-\u0C7F])", full_text, re.IGNORECASE):
                    ret_q = _strip_extra_honorifics_in_text(ret_q, max_keep=0)
                if ret_q and ret_q not in full_text:
                    ret_delta = f" {ret_q}" if full_text else ret_q
                    chunks.append(ret_delta)
                    yield {"event": "delta", "text": ret_delta}
                    full_text = "".join(chunks).strip()

            p_obj_guard = (call_memory or {}).get("customer_profile") or ctx.get("customer_profile") or {}
            rec_hw_guard = _recent_customer_answered_website(ctx.get("raw_history") or ctx.get("compact_history"), ctx["clean_query"])
            if (
                ctx.get("stage_label") == "GOAL_DISCOVER_WEBSITE"
                and str(p_obj_guard.get("has_website") or "unknown").lower() not in {"yes", "no"}
                and rec_hw_guard not in {"yes", "no"}
            ):
                if not full_text or "website" not in full_text.lower() or "?" not in full_text:
                    hon_w = ctx.get("honorific", "sir") if ctx.get("honorific", "sir") in {"sir", "madam", "అండి"} else "sir"
                    biz_w = _format_business_slot(p_obj_guard.get("business_type"))
                    if ctx["language"] == "English":
                        missing_w_q = f"Do you already have a website{', ' + hon_w if hon_w in {'sir', 'madam'} else ''}?"
                        w_q = f"Oh nice, {biz_w}! {missing_w_q}"
                    else:
                        missing_w_q = f"మీకు ఇప్పటికే ఏమైనా website ఉందా {hon_w}?"
                        w_q = f"ఓ, {biz_w} ఆ {hon_w}! {missing_w_q}"
                    if not full_text:
                        chunks.append(w_q)
                        yield {"event": "delta", "text": w_q}
                    else:
                        if not full_text.endswith((".", "!", "?", "।")):
                            chunks.append(".")
                            yield {"event": "delta", "text": "."}
                        if re.search(r"\b(?:sir|madam)\b|(?<![\u0C00-\u0C7F])అండి(?![\u0C00-\u0C7F])", full_text, re.IGNORECASE):
                            missing_w_q = _strip_extra_honorifics_in_text(missing_w_q, max_keep=0)
                        chunks.append(f" {missing_w_q}")
                        yield {"event": "delta", "text": f" {missing_w_q}"}
                    full_text = "".join(chunks).strip()

            if call_memory is not None and _sentence_repeats_no_website_pitch(full_text):
                call_memory["no_website_pitched"] = True
            if call_memory is not None and ("ఆన్లైన్" in full_text or "app లో bill generate చేయొచ్చు" in full_text):
                call_memory["offline_shop_explained"] = True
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
        else:
            full_text = "".join(chunks).strip()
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
