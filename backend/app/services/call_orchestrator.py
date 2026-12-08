"""Telephone AI customer support orchestrator reusing Gemini, RAG, and Neural TTS."""

from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.knowledge_service import KnowledgeService
from app.services.settings_service import SettingsService
from app.services.telephony.call_audio_service import (
    chunk_pcm_for_exotel,
    encode_pcm_base64,
    mp3_to_exotel_pcm,
)
from app.services.tts_service import synthesize_speech_mp3
from app.services.voice_orchestrator import (
    SUPPORTED_LANGUAGES,
    VoiceOrchestratorError,
    _call_gemini,
    generate_conversation_summary,
    validate_language,
)

GREETING_TEXTS: Dict[str, str] = {
    "English": (
        "Hello, thank you for calling HEITS support. I am the HEITS AI customer support "
        "assistant. How may I help you today?"
    ),
    "Telugu": (
        "నమస్కారం, HEITS సపోర్ట్‌కు కాల్ చేసినందుకు ధన్యవాదాలు. నేను HEITS AI కస్టమర్ సపోర్ట్ అసిస్టెంట్‌ను. "
        "నేను మీకు ఎలా సహాయపడగలను?"
    ),
    "Hindi": (
        "नमस्ते, HEITS सपोर्ट में कॉल करने के लिए धन्यवाद। मैं HEITS AI कस्टमर सपोर्ट असिस्टेंट हूँ। "
        "मैं आपकी क्या सहायता कर सकता हूँ?"
    ),
}

LANGUAGE_SWITCH_HINTS = {
    "telugu": "Telugu",
    "తెలుగు": "Telugu",
    "hindi": "Hindi",
    "हिन्दी": "Hindi",
    "हिंदी": "Hindi",
    "english": "English",
}

ESCALATION_KEYWORDS = (
    "human",
    "agent",
    "representative",
    "person",
    "transfer",
    "manager",
    "support team",
)


def detect_language_switch(text: str) -> Optional[str]:
    lower = text.lower()
    if any(w in lower for w in ("speak in", "switch to", "talk in", "change language", "మాట్లాడు", "बात")):
        for hint, lang in LANGUAGE_SWITCH_HINTS.items():
            if hint in lower:
                return lang
    return None


def detect_escalation_request(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in ESCALATION_KEYWORDS)


async def synthesize_exotel_chunks(
    text: str,
    *,
    language: str = "English",
    target_sample_rate: int = 8000,
) -> List[str]:
    """Synthesize neural TTS and return Base64 PCM chunks compliant with Exotel streaming."""
    mp3_bytes = await synthesize_speech_mp3(text, language=language)
    pcm_bytes = mp3_to_exotel_pcm(mp3_bytes, target_sample_rate=target_sample_rate)
    raw_chunks = chunk_pcm_for_exotel(pcm_bytes)
    return [encode_pcm_base64(chunk) for chunk in raw_chunks]


async def generate_telephone_reply(
    db: Session,
    *,
    caller_text: str,
    history: List[Dict[str, str]],
    language: str,
) -> Dict[str, Any]:
    """Generate a concise, RAG-grounded telephone response via Gemini 2.5 Flash."""
    validated_lang = validate_language(language)
    lang_meta = SUPPORTED_LANGUAGES[validated_lang]
    app_settings = SettingsService(db).get_or_create_default()

    # Check if caller asked to switch language or escalate to a human agent
    switched_to = detect_language_switch(caller_text)
    if switched_to:
        validated_lang = switched_to
        lang_meta = SUPPORTED_LANGUAGES[validated_lang]

    escalation_requested = detect_escalation_request(caller_text)
    top_k = max(1, min(20, app_settings.rag_top_k))
    total_chunks, matches, _mode = await KnowledgeService(db).search_knowledge_hybrid(
        caller_text, top_k=top_k
    )

    context_blocks = [
        f"[Source: {m['document_name']} | Chunk #{m['chunk_index']}]\n{m['content']}"
        for m in matches
    ]
    context_text = "\n\n".join(context_blocks)

    escalation_note = ""
    if escalation_requested and app_settings.human_transfer_enabled:
        escalation_note = (
            f" The caller requested human support. Acknowledge politely and mention that "
            f"you are flagging this call for {app_settings.escalation_queue}."
        )

    system_prompt = (
        "You are the HEITS AI Telephone Customer Support Agent answering an incoming phone call. "
        f"{lang_meta['instruction']} "
        "Keep every reply short, warm, and natural for phone audio (1 to 3 concise sentences). "
        "Never use markdown, bullet points, or URLs. "
        "STRICT GROUNDING RULE: Answer factual questions about HEITS using ONLY the Retrieved "
        "Knowledge Base Context and conversation history. If the answer is not in the retrieved "
        "documents, state clearly that you do not have that detail in the knowledge base and offer "
        "to clarify or note it for a HEITS human specialist."
        + escalation_note
    )

    if settings.GEMINI_API_KEY:
        model_name = settings.GEMINI_MODEL or "gemini-2.5-flash"
        reply_text = await _call_gemini(
            api_key=settings.GEMINI_API_KEY,
            model=model_name,
            system_prompt=system_prompt,
            context_text=context_text,
            history=history,
            query=caller_text,
            temperature=app_settings.temperature,
            max_tokens=min(240, app_settings.max_tokens),
        )
        return {
            "text": reply_text,
            "language": validated_lang,
            "escalation_status": "offered" if escalation_requested else "none",
            "grounded": len(matches) > 0,
            "sources": matches,
            "total_chunks_searched": total_chunks,
        }

    # Honest fallback if GEMINI_API_KEY is missing
    if matches:
        reply_text = matches[0]["content"]
    else:
        reply_text = (
            "I am the HEITS AI customer support assistant. Our live AI language model is "
            "not configured yet, and no matching document was found in the knowledge base."
        )
    return {
        "text": reply_text,
        "language": validated_lang,
        "escalation_status": "offered" if escalation_requested else "none",
        "grounded": len(matches) > 0,
        "sources": matches,
        "total_chunks_searched": total_chunks,
    }


async def build_post_call_summary(
    transcripts: List[Dict[str, str]],
    *,
    duration_seconds: int,
    language: str,
    escalation_status: str = "none",
) -> Dict[str, Any]:
    """Generate structured CallSummary fields after a telephone call ends."""
    customer_turns = [t["content"] for t in transcripts if t.get("speaker") == "customer"]
    customer_issue = customer_turns[0][:240] if customer_turns else "No caller speech captured"

    summary_text = await generate_conversation_summary(
        transcripts,
        duration_seconds=duration_seconds,
        language=language,
    )

    follow_up_required = escalation_status != "none" or len(customer_turns) == 0
    resolution_status = (
        "escalated"
        if escalation_status == "escalated"
        else "follow_up"
        if follow_up_required
        else "resolved"
    )

    return {
        "customer_issue": customer_issue,
        "summary_text": summary_text,
        "resolution_status": resolution_status,
        "follow_up_required": follow_up_required,
        "escalation_status": escalation_status,
    }
