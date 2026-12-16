"""Telephone AI customer support orchestrator reusing Gemini 2.5 Flash, Qdrant RAG, and Sarvam Bulbul TTS."""

import asyncio
import re
from typing import Any, AsyncIterator, Dict, List, Optional
import uuid

from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.sarvam_tts_service import (
    SarvamTtsError,
    extract_ready_tts_segment,
    prepare_for_speech,
    resolve_telephony_speaker,
    stream_sarvam_tts_websocket,
    synthesize_preferred_speech,
    synthesize_sarvam_tts,
)
from app.services.telephony.call_audio_service import (
    chunk_pcm_for_exotel,
    encode_pcm_base64,
    mp3_to_exotel_pcm,
)
from app.services.voice_orchestrator import (
    GREETING_TEXTS,
    SUPPORTED_LANGUAGES,
    VoiceOrchestratorError,
    build_initial_greeting,
    detect_language_switch,
    generate_assistant_response,
    generate_conversation_summary,
    stream_assistant_response,
    validate_language,
)


def normalize_text_for_telephone_speech(text: str, *, language: str = "English") -> str:
    """Delegate telephone speech normalization cleanly to shared prepare_for_speech helper."""
    return prepare_for_speech(text, language=language)


ESCALATION_KEYWORDS = (
    "human",
    "agent",
    "representative",
    "person",
    "transfer",
    "manager",
    "sales team",
    "support team",
    "call back",
    "callback",
    "call me back",
    "book a demo",
    "schedule a demo",
    "live demo",
    "custom pricing",
)


def detect_escalation_request(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in ESCALATION_KEYWORDS)


async def synthesize_exotel_chunks(
    text: str,
    *,
    language: str = "English",
    target_sample_rate: int = 8000,
    db: Optional[Session] = None,
    cloned_voice_id: Optional[str] = None,
    voice_id: Optional[str] = None,
) -> List[str]:
    """Synthesize conversational Bulbul V4 Flash speech (or explicit cloned voice) into Base64 PCM chunks for Exotel."""
    spoken_text = normalize_text_for_telephone_speech(text, language=language)
    if not spoken_text:
        return []
    speaker = resolve_telephony_speaker(language, voice_id=voice_id)
    try:
        if cloned_voice_id:
            res = await synthesize_preferred_speech(
                spoken_text,
                db=db,
                cloned_voice_id=cloned_voice_id,
                language=language,
                voice_id=speaker,
                output_audio_codec="mp3",
                sample_rate=24000,
            )
            pcm_bytes = mp3_to_exotel_pcm(res.audio_bytes, target_sample_rate=target_sample_rate)
        elif settings.TELEPHONY_USE_CLONED_VOICE and db is not None:
            res = await synthesize_preferred_speech(
                spoken_text,
                db=db,
                language=language,
                voice_id=speaker,
                output_audio_codec="mp3",
                sample_rate=24000,
            )
            pcm_bytes = mp3_to_exotel_pcm(res.audio_bytes, target_sample_rate=target_sample_rate)
        else:
            res = await synthesize_sarvam_tts(
                spoken_text,
                language=language,
                voice_id=speaker,
                output_audio_codec="mp3",
                sample_rate=22050,
                pace=settings.TELEPHONY_TTS_PACE,
                temperature=settings.TELEPHONY_TTS_TEMPERATURE,
                pitch=settings.TELEPHONY_TTS_PITCH,
            )
            pcm_bytes = mp3_to_exotel_pcm(res.audio_bytes, target_sample_rate=target_sample_rate)
    except SarvamTtsError as exc:
        raise VoiceOrchestratorError(exc.code, exc.message) from exc
    raw_chunks = chunk_pcm_for_exotel(pcm_bytes)
    return [encode_pcm_base64(chunk) for chunk in raw_chunks]


async def stream_exotel_speech_pcm(
    text_segments: AsyncIterator[str],
    *,
    language: str = "English",
    target_sample_rate: int = 8000,
    voice_id: Optional[str] = None,
) -> AsyncIterator[bytes]:
    """Stream natural spoken segments directly via Bulbul V4 Flash linear16 8kHz WS into Exotel PCM chunks."""
    speaker = resolve_telephony_speaker(language, voice_id=voice_id)
    pcm_carry = bytearray()
    chunk_target = 6400  # 400ms @ 8kHz 16-bit mono (multiple of 320)

    async def _normalized_segments() -> AsyncIterator[str]:
        async for raw_seg in text_segments:
            spoken = normalize_text_for_telephone_speech(raw_seg, language=language)
            if spoken:
                yield spoken

    async for audio_bytes, _media_type, _sp in stream_sarvam_tts_websocket(
        _normalized_segments(),
        language=language,
        voice_id=speaker,
        sample_rate=target_sample_rate,
        output_audio_codec="linear16",
        pace=settings.TELEPHONY_TTS_PACE,
        temperature=settings.TELEPHONY_TTS_TEMPERATURE,
        pitch=settings.TELEPHONY_TTS_PITCH,
        min_buffer_size=80,
        max_chunk_length=250,
    ):
        if not audio_bytes:
            continue
        usable = len(audio_bytes) - (len(audio_bytes) % 2)
        if usable <= 0:
            continue
        pcm_carry.extend(audio_bytes[:usable])
        while len(pcm_carry) >= chunk_target:
            out = bytes(pcm_carry[:chunk_target])
            del pcm_carry[:chunk_target]
            for aligned in chunk_pcm_for_exotel(out, chunk_size=chunk_target):
                yield aligned

    if pcm_carry:
        usable = len(pcm_carry) - (len(pcm_carry) % 2)
        if usable > 0:
            for aligned in chunk_pcm_for_exotel(bytes(pcm_carry[:usable]), chunk_size=chunk_target):
                yield aligned


async def stream_telephone_reply(
    db: Session,
    *,
    caller_text: str,
    history: List[Dict[str, str]],
    language: str,
    customer_id: Optional[uuid.UUID] = None,
    customer_name: Optional[str] = None,
    fallback_language: str = "Telugu",
    identity_verified: bool = False,
) -> AsyncIterator[Dict[str, Any]]:
    """Stream telephone AI response tokens sharing unified intent + hybrid RAG orchestration."""
    validated_lang = validate_language(language, allow_auto=True)
    switched_to = detect_language_switch(caller_text)
    if switched_to:
        validated_lang = switched_to

    async for ev in stream_assistant_response(
        db,
        query=caller_text,
        history=history,
        customer_id=customer_id,
        customer_name=customer_name,
        language_override=validated_lang,
        fallback_language=fallback_language,
        channel="telephone",
        identity_verified=identity_verified,
        max_tokens_override=220,
    ):
        yield ev


async def generate_telephone_reply(
    db: Session,
    *,
    caller_text: str,
    history: List[Dict[str, str]],
    language: str,
    customer_id: Optional[uuid.UUID] = None,
    customer_name: Optional[str] = None,
    fallback_language: str = "Telugu",
    identity_verified: bool = False,
) -> Dict[str, Any]:
    """Generate a telephone call-agent response sharing the unified intent + hybrid RAG orchestrator."""
    validated_lang = validate_language(language, allow_auto=True)
    switched_to = detect_language_switch(caller_text)
    if switched_to:
        validated_lang = switched_to

    res = await generate_assistant_response(
        db,
        query=caller_text,
        history=history,
        customer_id=customer_id,
        customer_name=customer_name,
        language_override=validated_lang,
        fallback_language=fallback_language,
        channel="telephone",
        identity_verified=identity_verified,
        max_tokens_override=240,
    )
    return {
        "text": res["text"],
        "language": res["language"],
        "escalation_status": res.get("escalation_status", "none"),
        "grounded": res.get("grounded", False),
        "intent_route": res.get("intent_route"),
        "rag_used": res.get("rag_used", False),
        "general_knowledge_used": res.get("general_knowledge_used", False),
        "sources": res.get("sources", []),
        "total_chunks_searched": res.get("total_chunks_searched", 0),
    }


async def build_post_call_summary(
    transcripts: List[Dict[str, str]],
    *,
    duration_seconds: int,
    language: str,
    escalation_status: str = "none",
) -> Dict[str, Any]:
    """Generate structured CallSummary + MyShopzzy sales CRM fields after a telephone call ends."""
    from app.services.sales_crm_service import extract_sales_crm_insights

    customer_turns = [t["content"] for t in transcripts if t.get("speaker") == "customer"]
    customer_issue = customer_turns[0][:240] if customer_turns else "No caller speech captured"

    crm = extract_sales_crm_insights(transcripts)
    summary_text = await generate_conversation_summary(
        transcripts,
        duration_seconds=duration_seconds,
        language=language,
    )

    follow_up_required = (
        escalation_status != "none"
        or bool(crm.get("callback_requested"))
        or len(customer_turns) == 0
    )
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
        "lead_status": crm.get("lead_status"),
        "business_type": crm.get("business_type"),
        "recommended_plan": crm.get("recommended_plan"),
        "call_outcome": crm.get("call_outcome"),
    }
