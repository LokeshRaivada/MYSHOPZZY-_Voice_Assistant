"""Real-time WebSocket voice session handler, streaming pipeline, TTS endpoints, and status."""

import asyncio
import base64
from collections import deque
import copy
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Set

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import authenticate_websocket_user, get_current_user
from app.core.config import settings
from app.core.database import SessionLocal, get_db
from app.core.exceptions import AppException
from app.models.customer import Customer
from app.models.user import User
from app.repositories.customer_repository import CustomerRepository
from app.schemas.conversations import (
    ConversationCreate,
    ConversationMessageCreate,
    ConversationSummaryUpsert,
    ConversationUpdate,
)
from app.services.audit_service import record_audit_event
from app.services.conversation_service import ConversationService
from app.services.sales_crm_service import (
    apply_crm_insights_to_customer,
    extract_sales_crm_insights,
)
from app.services.gemini_service import (
    check_gemini_health,
    warm_gemini_llm_and_embeddings,
)
from app.services.memory_service import session_memory
from app.services.qdrant_service import (
    check_qdrant_health,
    get_qdrant_client,
    warm_qdrant_vector_cache,
)
from app.services.sarvam_stt_service import (
    SarvamSttError,
    SarvamStreamingSttSession,
    _normalize_sarvam_lang,
    detect_ambiguous_customer_name,
    detect_stt_hallucination,
    get_sarvam_stt_status,
    merge_stt_fragments,
    save_debug_stt_turn,
    transcribe_sarvam_audio,
    transcribe_sarvam_pcm,
    warm_stt_client,
)
from app.services.sarvam_tts_service import (
    SARVAM_VOICE_CATALOG,
    SarvamTtsError,
    extract_ready_tts_segment,
    get_cached_backchannel_wav_chunks,
    get_cached_filler_wav_chunks,
    get_cached_reaction_wav_chunks,
    get_cached_static_reply_wav_chunks,
    get_or_pregenerate_greeting_wav_chunks,
    get_or_synth_filler_wav_chunks,
    get_sarvam_tts_status,
    get_unified_voice_config,
    iter_pregenerated_greeting_wav_chunks,
    mask_voice_id,
    pick_context_reaction,
    resolve_active_cloned_voice,
    resolve_configured_speech_pace,
    resolve_sarvam_speaker,
    schedule_tts_stt_audit,
    stream_sarvam_tts_websocket,
    synthesize_preferred_speech,
    synthesize_sarvam_tts,
    trim_pcm_silence,
)
from app.services.telephony.call_audio_service import pcm_to_wav_bytes
from app.services.settings_service import SettingsService
from app.services.call_orchestrator import normalize_text_for_telephone_speech
from app.services.voice_orchestrator import (
    GREETING_TEXTS,
    OUTBOUND_GREETING_TEXTS,
    SUPPORTED_LANGUAGES,
    TENGLISH_SILENCE_CHECK_PROMPT,
    TENGLISH_UNCLEAR_SPEECH_PROMPT,
    VoiceOrchestratorError,
    _REACTION_EXTRACT_RE,
    analyze_multilingual_turn,
    build_initial_greeting,
    detect_language_switch,
    generate_assistant_response,
    generate_conversation_summary,
    get_llm_status,
    get_silence_check_prompt,
    remove_repeated_turn_phrases,
    resolve_customer_honorific,
    resolve_effective_language,
    stream_assistant_response,
    strip_leading_reaction,
    validate_language,
)

logger = logging.getLogger("myshopzzy.voice_ws")
_ORIG_SYNTH_SARVAM = synthesize_sarvam_tts
_ORIG_TRANSCRIBE_SARVAM = transcribe_sarvam_audio
_RECOVERABLE_LLM_ERROR_CODES = {
    "GEMINI_RATE_LIMITED",
    "GEMINI_TIMEOUT",
    "GEMINI_SERVER_ERROR",
    "GEMINI_EMPTY_RESPONSE",
}

router = APIRouter(
    prefix="/voice",
    tags=["Voice Pipeline"],
    dependencies=[Depends(get_current_user)],
)
ws_router = APIRouter(tags=["Voice WebSocket"])


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3000)
    language: str = Field(default="English", max_length=40)
    voice_id: Optional[str] = Field(default=None, max_length=120)
    provider: Optional[str] = Field(default=None, max_length=32)
    pace: Optional[float] = Field(default=None, ge=0.7, le=1.6)


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="English", max_length=40)
    conversation_id: Optional[uuid.UUID] = None


async def _run_rag_turn_and_persist(
    *,
    db: Session,
    conv_service: ConversationService,
    conversation_id: uuid.UUID,
    user_text: str,
    active_language: str,
    customer_id: Optional[uuid.UUID] = None,
    customer_record: Optional[Any] = None,
    detected_code: Optional[str] = None,
    call_memory: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist user query, fetch memory + RAG + LLM response, and persist AI reply."""
    resolved_user_lang = resolve_effective_language(
        active_language,
        text_sample=user_text,
        detected_code=detected_code,
    )
    conv_service.add_message(
        conversation_id,
        ConversationMessageCreate(speaker="customer", content=user_text),
    )

    app_settings = SettingsService(db).get_or_create_default()
    history = (
        session_memory.get_history(
            str(conversation_id), max_turns=app_settings.memory_window_turns
        )
        if app_settings.memory_enabled
        else []
    )

    if app_settings.memory_enabled:
        session_memory.append_turn(
            str(conversation_id),
            role="customer",
            content=user_text,
            ttl_minutes=app_settings.redis_session_ttl_mins,
            max_turns=app_settings.memory_window_turns,
        )

    result = await generate_assistant_response(
        db,
        query=user_text,
        history=history,
        customer_id=customer_id,
        customer_record=customer_record,
        language_override=resolved_user_lang,
        detected_code=detected_code,
        channel="web",
        identity_verified=(customer_id is not None),
        call_memory=call_memory,
    )

    conv_service.add_message(
        conversation_id,
        ConversationMessageCreate(speaker="ai", content=result["text"]),
    )

    if app_settings.memory_enabled:
        session_memory.append_turn(
            str(conversation_id),
            role="ai",
            content=result["text"],
            ttl_minutes=app_settings.redis_session_ttl_mins,
            max_turns=app_settings.memory_window_turns,
        )

    return result


@router.post(
    "/chat",
    summary="Send Text Query to Gemini 2.5 Flash + Qdrant RAG Without Active Mic WebSocket",
)
async def voice_text_chat_endpoint(
    request: Request,
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Allow authenticated chat queries to hit Gemini 2.5 Flash + Qdrant + PostgreSQL RAG."""
    clean_text = (payload.text or "").strip()
    if not clean_text:
        raise AppException(
            message="Please enter a non-empty question.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="EMPTY_QUERY",
        )

    try:
        validated_lang = validate_language(payload.language, allow_auto=True)
        resolved_lang = resolve_effective_language(validated_lang, text_sample=clean_text)
    except VoiceOrchestratorError as exc:
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_400_BAD_REQUEST,
            code=exc.code,
        ) from exc

    conv_service = ConversationService(db)
    conversation = None
    if payload.conversation_id is not None:
        conversation = conv_service.get_conversation(
            payload.conversation_id, include_relations=False
        )
        if (
            current_user.role != "ADMIN"
            and conversation.customer_id != current_user.customer_id
        ):
            record_audit_event(
                db,
                action="ACCESS_DENIED",
                status="denied",
                user=current_user,
                resource_type="conversation",
                resource_id=str(conversation.id),
                detail="Cross-customer chat request denied.",
                ip_address=request.client.host if request.client else None,
            )
            raise AppException(
                message="You do not have permission to access another customer's conversation.",
                status_code=status.HTTP_403_FORBIDDEN,
                code="FORBIDDEN",
            )
    else:
        customer = _resolve_or_create_visitor(
            db,
            str(current_user.customer_id) if current_user.customer_id else None,
        )
        conversation = conv_service.create_conversation(
            ConversationCreate(
                customer_id=customer.id,
                channel="web_chat",
                status="active",
                language=resolved_lang,
                enquiry_category=customer.enquiry_category or "Text Chat",
            )
        )

    customer_scope_id = (
        current_user.customer_id if current_user.role != "ADMIN" else None
    )
    try:
        result = await _run_rag_turn_and_persist(
            db=db,
            conv_service=conv_service,
            conversation_id=conversation.id,
            user_text=clean_text,
            active_language=validated_lang,
            customer_id=customer_scope_id,
        )
    except VoiceOrchestratorError as exc:
        logger.warning(
            "REST /voice/chat failed conv_id=%s request_id=%s model=%s status=%s reason=%s latency_ms=%s code=%s",
            conversation.id,
            getattr(exc, "request_id", None),
            getattr(exc, "model", None) or settings.GEMINI_MODEL,
            getattr(exc, "status_code", None),
            getattr(exc, "failure_reason", None) or exc.code.lower(),
            getattr(exc, "latency_ms", None),
            exc.code,
        )
        http_status = (
            getattr(exc, "status_code", None)
            if getattr(exc, "status_code", None) in {400, 429, 503, 504}
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        raise AppException(
            message=exc.message,
            status_code=http_status,
            code=exc.code,
            details={
                "request_id": getattr(exc, "request_id", None),
                "model": getattr(exc, "model", None) or settings.GEMINI_MODEL,
                "status_code": getattr(exc, "status_code", None),
                "failure_reason": getattr(exc, "failure_reason", None),
                "latency_ms": getattr(exc, "latency_ms", None),
                "fallback_text": getattr(exc, "fallback_text", None),
            },
        ) from exc

    return {
        "status": "ok",
        "conversation_id": str(conversation.id),
        "text": result["text"],
        "mode": result["mode"],
        "model": result.get("model"),
        "grounded": result.get("grounded", False),
        "language": result["language"],
        "requested_language": validated_lang,
        "bcp47": result["bcp47"],
        "rag_ms": result.get("rag_ms"),
        "llm_ms": result.get("llm_ms"),
        "intent_route": result.get("intent_route"),
        "rag_used": result.get("rag_used", False),
        "general_knowledge_used": result.get("general_knowledge_used", False),
        "escalation_status": result.get("escalation_status", "none"),
        "total_chunks_searched": result["total_chunks_searched"],
        "sources": [
            {
                "document_name": s["document_name"],
                "chunk_index": s["chunk_index"],
                "score": s["score"],
            }
            for s in result["sources"]
        ],
    }


@router.get(
    "/status",
    summary="Voice Pipeline & Memory Status",
)
async def voice_pipeline_status(db: Session = Depends(get_db)) -> Dict[str, Any]:
    app_settings = SettingsService(db).get_or_create_default()
    gemini_health, qdrant_health = await asyncio.gather(
        check_gemini_health(),
        check_qdrant_health(),
    )
    stt_status = get_sarvam_stt_status()
    tts_status = get_sarvam_tts_status(db=db)
    return {
        "status": "ok",
        "websocket_path": "/ws/voice",
        "memory_backend": session_memory.backend_name,
        "memory_enabled": app_settings.memory_enabled,
        "llm": get_llm_status(),
        "gemini": gemini_health,
        "qdrant": qdrant_health,
        "stt": stt_status,
        "tts": tts_status,
        "language": app_settings.language,
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
        "auto_detect_supported": True,
        "stt_provider": app_settings.stt_provider,
        "tts_provider": tts_status["configured_provider"],
        "cloned_voice": tts_status.get("active_cloned_voice"),
    }


@router.post(
    "/transcribe",
    summary="Transcribe Speech Audio with Sarvam AI Saaras v4",
)
async def transcribe_audio_endpoint(
    audio: UploadFile = File(...),
    language: str = Form("Auto"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Validate and transcribe uploaded audio via plain Sarvam Saaras v4 (no prompts or keyterms)."""
    try:
        validated_lang = validate_language(language, allow_auto=True)
        audio_bytes = await audio.read()
        result = await transcribe_sarvam_audio(audio_bytes, language=validated_lang, db=db)
        return {"status": "ok", **result}
    except VoiceOrchestratorError as exc:
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_400_BAD_REQUEST,
            code=exc.code,
        ) from exc
    except SarvamSttError as exc:
        http_status = status.HTTP_400_BAD_REQUEST
        if exc.code == "AUDIO_TOO_LARGE":
            http_status = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
        elif exc.code in {"SARVAM_API_KEY_MISSING", "SARVAM_STT_FAILED", "SARVAM_STT_TIMEOUT", "INVALID_SARVAM_API_KEY"}:
            http_status = status.HTTP_503_SERVICE_UNAVAILABLE
        raise AppException(
            message=exc.message,
            status_code=http_status,
            code=exc.code,
        ) from exc


def _build_tts_audio_response(result: Any, *, pace: Optional[float] = None) -> Response:
    headers = {"X-TTS-Provider": result.provider}
    if result.voice_id:
        headers["X-TTS-Voice-Id"] = result.voice_id
    if result.sample_rate:
        headers["X-TTS-Sample-Rate"] = str(result.sample_rate)
    if pace is not None:
        headers["X-TTS-Pace"] = str(pace)
    return Response(
        content=result.audio_bytes,
        media_type=result.media_type,
        headers=headers,
    )


def _raise_tts_http_error(exc: Exception) -> None:
    if isinstance(exc, SarvamTtsError):
        http_status = status.HTTP_503_SERVICE_UNAVAILABLE
        if exc.code in {"EMPTY_TTS_TEXT"}:
            http_status = status.HTTP_400_BAD_REQUEST
        raise AppException(
            message=exc.message,
            status_code=http_status,
            code=exc.code,
        ) from exc
    if isinstance(exc, VoiceOrchestratorError):
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_400_BAD_REQUEST,
            code=exc.code,
        ) from exc
    if isinstance(exc, ValueError):
        raise AppException(
            message=str(exc),
            status_code=status.HTTP_400_BAD_REQUEST,
            code="EMPTY_TTS_TEXT",
        ) from exc
    raise AppException(
        message="Sarvam TTS service is temporarily unavailable.",
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        code="TTS_UNAVAILABLE",
        details=exc.__class__.__name__,
    ) from exc


@router.get(
    "/tts/voices",
    summary="List Sarvam Bulbul v4 Flash Voices",
)
async def list_sarvam_voices_endpoint(language: Optional[str] = None) -> Dict[str, Any]:
    try:
        voices = SARVAM_VOICE_CATALOG
        if language:
            validated = validate_language(language)
            voices = [v for v in SARVAM_VOICE_CATALOG if v["language"] == validated]
        tts_meta = get_sarvam_tts_status()
        return {
            "status": "ok",
            "provider": "sarvam",
            "model": settings.SARVAM_TTS_MODEL,
            "sarvam_ready": tts_meta["ready"],
            "voices": voices,
            "supported_languages": tts_meta["supported_languages"],
        }
    except VoiceOrchestratorError as exc:
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_400_BAD_REQUEST,
            code=exc.code,
        ) from exc


@router.post(
    "/tts",
    summary="Synthesize Speech Audio Using Active Cloned Voice (with Bulbul Fallback)",
)
async def synthesize_tts_endpoint(
    payload: TtsRequest,
    db: Session = Depends(get_db),
) -> Response:
    try:
        active_clone = resolve_active_cloned_voice(db)
        unified_cfg = get_unified_voice_config(
            language=payload.language,
            voice_id=payload.voice_id or settings.SARVAM_TTS_SPEAKER_TE,
            pace=payload.pace,
        )
        effective_pace = (
            resolve_configured_speech_pace(db, payload.pace)
            if active_clone
            else unified_cfg.pace
        )
        result = await synthesize_preferred_speech(
            payload.text,
            db=db,
            language=payload.language,
            voice_id=unified_cfg.speaker,
            pace=effective_pace,
            fallback_fn=synthesize_sarvam_tts,
        )
        return _build_tts_audio_response(result, pace=effective_pace)
    except Exception as exc:
        _raise_tts_http_error(exc)


def _resolve_or_create_visitor(db: Session, customer_id_str: Optional[str]) -> Customer:
    repo = CustomerRepository(db)
    if customer_id_str:
        try:
            existing = repo.get_by_id(uuid.UUID(customer_id_str))
            if existing is not None:
                return existing
        except ValueError:
            pass

    visitor = repo.get_by_external_id("WEB-VOICE-VISITOR")
    if visitor is not None:
        if visitor.name != "Web Voice Visitor" or visitor.phone is not None:
            visitor.name = "Web Voice Visitor"
            visitor.phone = None
            db.commit()
            db.refresh(visitor)
        return visitor

    return repo.create(
        Customer(
            external_id="WEB-VOICE-VISITOR",
            name="Web Voice Visitor",
            customer_type="New Customer",
            enquiry_category="Web Voice Session",
            preferred_language="English",
        )
    )


_BACKCHANNEL_ONLY_WORDS = {
    "హా", "హా!", "హలో", "ఓకే", "ok", "okay", "అవును", "అవునండి", "సరే",
    "hmm", "uh", "ah", "haa", "haan", "ji", "yes", "yeah", "uh-huh",
}


def _count_real_barge_in_words(text: str) -> int:
    """Count non-backchannel words so 'హా / ok / అవును' never count as a 2+ word interruption."""
    raw_tokens = re.findall(r"[^\s,.!?।]+", (text or "").strip())
    real = [t for t in raw_tokens if t.lower() not in _BACKCHANNEL_ONLY_WORDS and len(t) >= 2]
    return len(real)


def _is_short_backchannel_ack(text: str) -> bool:
    tokens = re.findall(r"[^\s,.!?।]+", (text or "").strip())
    if not tokens or "?" in (text or ""):
        return False
    return len(tokens) <= 2 and _count_real_barge_in_words(text) == 0


def _update_interrupted_history_sync(
    *,
    conversation_id: uuid.UUID,
    ai_msg_id: Optional[uuid.UUID],
    played_text: str,
) -> None:
    """Persist ONLY the actually-played prefix + '[interrupted]' in PostgreSQL & session_memory."""
    clean_played = (played_text or "").strip()
    marked = f"{clean_played} [interrupted]" if clean_played else "[interrupted]"
    session_memory.replace_last_ai_turn(
        str(conversation_id),
        marked if clean_played else None,
    )
    if SessionLocal is None:
        return
    up_db: Session = SessionLocal()
    try:
        from app.models.conversation_message import ConversationMessage

        msg_row = None
        if ai_msg_id is not None:
            msg_row = up_db.get(ConversationMessage, ai_msg_id)
        if msg_row is None:
            msg_row = (
                up_db.query(ConversationMessage)
                .filter(
                    ConversationMessage.conversation_id == conversation_id,
                    ConversationMessage.speaker == "ai",
                )
                .order_by(ConversationMessage.sequence_number.desc())
                .first()
            )
        if msg_row is not None:
            msg_row.content = marked
            up_db.commit()
    except Exception:
        logger.exception("BARGE_DEBUG interrupted_history_update_failed conv_id=%s", conversation_id)
    finally:
        up_db.close()


def _persist_turn_messages_db_sync(
    *,
    conversation_id: uuid.UUID,
    user_text: str,
    ai_text: str,
    crm_patch: Optional[Dict[str, Any]] = None,
) -> Optional[uuid.UUID]:
    if SessionLocal is None:
        return None
    turn_db: Session = SessionLocal()
    ai_msg_id: Optional[uuid.UUID] = None
    try:
        from app.models.conversation import Conversation

        conv_service = ConversationService(turn_db)
        conv_service.add_message(
            conversation_id,
            ConversationMessageCreate(speaker="customer", content=user_text),
        )
        ai_msg = conv_service.add_message(
            conversation_id,
            ConversationMessageCreate(speaker="ai", content=ai_text),
        )
        ai_msg_id = ai_msg.id
        if crm_patch:
            conv = turn_db.get(Conversation, conversation_id)
            if conv is not None:
                if crm_patch.get("business_type"):
                    conv.enquiry_category = str(crm_patch["business_type"])[:120]
                    turn_db.commit()
                if conv.customer_id is not None:
                    apply_crm_insights_to_customer(turn_db, conv.customer_id, crm_patch)
                    if crm_patch.get("customer_phone") or crm_patch.get("customer_name"):
                        from app.models.customer import Customer

                        cust_row = turn_db.get(Customer, conv.customer_id)
                        if cust_row is not None and getattr(cust_row, "external_id", None) != "WEB-VOICE-VISITOR":
                            if crm_patch.get("customer_phone"):
                                cust_row.phone = str(crm_patch["customer_phone"])[:40]
                            if crm_patch.get("customer_name"):
                                cust_row.name = str(crm_patch["customer_name"])[:160]
                            turn_db.commit()
        app_settings = SettingsService(turn_db).get_cached_default()
        if app_settings.memory_enabled:
            session_memory.append_turn(
                str(conversation_id),
                role="customer",
                content=user_text,
                ttl_minutes=app_settings.redis_session_ttl_mins,
                max_turns=app_settings.memory_window_turns,
            )
            session_memory.append_turn(
                str(conversation_id),
                role="ai",
                content=ai_text,
                ttl_minutes=app_settings.redis_session_ttl_mins,
                max_turns=app_settings.memory_window_turns,
            )
    finally:
        turn_db.close()
    return ai_msg_id


async def _persist_turn_messages(
    *,
    conversation_id: uuid.UUID,
    user_text: str,
    ai_text: str,
    crm_patch: Optional[Dict[str, Any]] = None,
) -> Optional[uuid.UUID]:
    """Persist completed user + AI turn messages and stage CRM updates to PostgreSQL off the event loop."""
    return await asyncio.to_thread(
        _persist_turn_messages_db_sync,
        conversation_id=conversation_id,
        user_text=user_text,
        ai_text=ai_text,
        crm_patch=crm_patch,
    )


async def _execute_non_streaming_query(
    *,
    safe_send: Any,
    conversation_id: uuid.UUID,
    customer_scope_id: Optional[uuid.UUID],
    user_text: str,
    requested_language: str,
    resolved_language: str,
    detected_code: Optional[str],
    active_tts_provider: str,
    utterance_id: str,
    turn_seq: int,
    stt_ms: Optional[float] = None,
    turn_started_at: float,
    call_memory: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Preserve single-response WebSocket frame sequence for non-streaming turns."""
    await safe_send(
        {
            "type": "status",
            "state": "processing",
            "conversation_state": "PROCESSING",
            "subphase": "generating",
            "utterance_id": utterance_id,
            "turn_seq": turn_seq,
        }
    )

    if SessionLocal is None:
        return None
    turn_db: Session = SessionLocal()
    try:
        conv_service = ConversationService(turn_db)
        result = await _run_rag_turn_and_persist(
            db=turn_db,
            conv_service=conv_service,
            conversation_id=conversation_id,
            user_text=user_text,
            active_language=resolved_language,
            customer_id=customer_scope_id,
            detected_code=detected_code,
            call_memory=call_memory,
        )
    except VoiceOrchestratorError as exc:
        recoverable = exc.code in _RECOVERABLE_LLM_ERROR_CODES
        logger.warning(
            "WS non-streaming turn failed conv_id=%s utt_id=%s request_id=%s model=%s status=%s reason=%s latency_ms=%s code=%s",
            conversation_id,
            utterance_id,
            getattr(exc, "request_id", None),
            getattr(exc, "model", None) or settings.GEMINI_MODEL,
            getattr(exc, "status_code", None),
            getattr(exc, "failure_reason", None) or exc.code.lower(),
            getattr(exc, "latency_ms", None),
            exc.code,
        )
        await safe_send(
            {
                "type": "error",
                "code": exc.code,
                "message": exc.message,
                "status_code": getattr(exc, "status_code", None),
                "request_id": getattr(exc, "request_id", None),
                "model": getattr(exc, "model", None) or settings.GEMINI_MODEL,
                "failure_reason": getattr(exc, "failure_reason", None),
                "latency_ms": getattr(exc, "latency_ms", None),
                "fallback_text": getattr(exc, "fallback_text", None),
                "language": getattr(exc, "language", None) or resolved_language,
                "state": "listening" if recoverable else "error",
                "conversation_state": "LISTENING" if recoverable else "ERROR",
                "recoverable": recoverable,
                "utterance_id": utterance_id,
                "turn_seq": turn_seq,
            }
        )
        return None
    except Exception as exc:
        logger.exception(
            "WS non-streaming unexpected error conv_id=%s utt_id=%s type=%s",
            conversation_id,
            utterance_id,
            exc.__class__.__name__,
        )
        await safe_send(
            {
                "type": "error",
                "code": "VOICE_TURN_FAILED",
                "message": "Unable to generate a response right now. Please try again.",
                "state": "listening",
                "conversation_state": "LISTENING",
                "recoverable": True,
                "utterance_id": utterance_id,
                "turn_seq": turn_seq,
            }
        )
        return None
    finally:
        turn_db.close()

    total_ms = round((time.perf_counter() - turn_started_at) * 1000.0, 1)
    await safe_send(
        {
            "type": "ai_response",
            "conversation_id": str(conversation_id),
            "utterance_id": utterance_id,
            "turn_seq": turn_seq,
            "text": result["text"],
            "mode": result["mode"],
            "model": result.get("model"),
            "grounded": result.get("grounded", False),
            "language": result["language"],
            "requested_language": requested_language,
            "bcp47": result["bcp47"],
            "total_chunks_searched": result["total_chunks_searched"],
            "sources": [
                {
                    "document_name": s["document_name"],
                    "chunk_index": s["chunk_index"],
                    "score": s["score"],
                }
                for s in result["sources"]
            ],
            "metrics": {
                "stt_ms": stt_ms,
                "rag_ms": result.get("rag_ms"),
                "llm_ms": result.get("llm_ms"),
                "tts_ms": None,
                "total_ms": total_ms,
            },
            "tts_provider": active_tts_provider,
            "state": "speaking",
            "conversation_state": "ASSISTANT_SPEAKING",
        }
    )
    return result["language"]


async def _execute_streaming_query(
    *,
    safe_send: Any,
    is_cancelled: Any,
    conversation_id: uuid.UUID,
    customer_scope_id: Optional[uuid.UUID],
    customer_name: Optional[str] = None,
    customer_record: Optional[Any] = None,
    user_text: str,
    requested_language: str,
    resolved_language: str,
    fallback_language: str = "Telugu",
    detected_code: Optional[str],
    active_tts_provider: str,
    active_voice_id: Optional[str],
    utterance_id: str,
    turn_seq: int,
    stt_ms: Optional[float] = None,
    turn_started_at: float,
    speech_silence_ms: Optional[float] = None,
    spec_events: Optional[List[Dict[str, Any]]] = None,
    speculative_hit: bool = False,
    call_memory: Optional[Dict[str, Any]] = None,
    turn_playback_registry: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[str]:
    """Stream Gemini 2.5 Flash tokens and pipeline Sarvam Bulbul v4 Flash chunks over WS."""
    if is_cancelled() or SessionLocal is None:
        return None
    if turn_playback_registry is not None:
        turn_playback_registry[utterance_id] = {
            "utterance_id": utterance_id,
            "user_text": user_text,
            "full_text": "",
            "sent_segments": [],
            "persist_task": None,
            "crm_patch": None,
            "ai_msg_id": None,
            "interrupted": False,
            "response_mode": "short",
            "reply_audio_seconds": None,
        }

    await safe_send(
        {
            "type": "status",
            "state": "processing",
            "conversation_state": "PROCESSING",
            "subphase": "generating",
            "utterance_id": utterance_id,
            "turn_seq": turn_seq,
        }
    )

    turn_db: Session = SessionLocal()
    tts_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    tts_worker_task: Optional[asyncio.Task] = None
    persist_task: Optional[asyncio.Task] = None
    filler_task: Optional[asyncio.Task] = None
    tts_stats: Dict[str, Any] = {
        "chunk_count": 0,
        "total_tts_ms": 0.0,
        "first_audio_chunk_ms": None,
        "actual_provider": None,
        "actual_voice_id": None,
        "cloned_fallback_used": False,
        "failed": False,
        "failure_reason": "",
        "pcm_bytes_total": 0,
        "filler_used": False,
        "filler_ms": None,
        "filler_text": None,
        "reaction_prefix": None,
        "first_seg_has_reaction": False,
    }
    resolved_lang_holder = [resolved_language]

    try:
        app_settings = SettingsService(turn_db).get_cached_default()
        active_clone = resolve_active_cloned_voice(turn_db)
        effective_clone_id = active_clone["voice_id"] if active_clone else None
        effective_clone_name = active_clone["voice_name"] if active_clone else None
        history = (
            session_memory.get_compact_history(
                str(conversation_id), recent_turns=6
            )
            if app_settings.memory_enabled
            else []
        )

        tts_meta = get_sarvam_tts_status()
        unified_cfg = get_unified_voice_config(
            language=resolved_language,
            voice_id=active_voice_id or settings.SARVAM_TTS_SPEAKER_TE,
        )
        configured_pace = resolve_configured_speech_pace(
            None,
            getattr(app_settings, "speech_pace", None),
        )
        bulbul_pace = unified_cfg.pace
        locked_session_speaker = active_voice_id or unified_cfg.speaker
        effective_turn_pace = configured_pace if effective_clone_id else bulbul_pace
        use_server_sarvam = (
            active_tts_provider in {"sarvam", "sarvam_voice_cloning"}
            and bool(tts_meta.get("ready"))
        )
        planned_tts_provider = (
            "sarvam_voice_cloning"
            if (use_server_sarvam and effective_clone_id)
            else ("sarvam" if use_server_sarvam else "browser")
        )
        use_ws_bulbul_stream = (
            use_server_sarvam
            and not effective_clone_id
            and synthesize_sarvam_tts is _ORIG_SYNTH_SARVAM
        )
        tts_sem = asyncio.Semaphore(3)
        synth_tasks: Set[asyncio.Task] = set()
        ws_seg_queue: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=32)
        ws_tts_task: Optional[asyncio.Task] = None
        ws_fallback_needed = False

        def _speaker_for_turn(_seg_lang: str) -> str:
            # Always keep ONE locked speaker across the entire call; only language_code changes on switch
            return locked_session_speaker

        async def _synthesize_segment(seg_text: str, seg_lang: str):
            turn_voice_hint = _speaker_for_turn(seg_lang)
            async with tts_sem:
                if effective_clone_id:
                    return await synthesize_preferred_speech(
                        seg_text,
                        cloned_voice_id=effective_clone_id,
                        language=seg_lang,
                        voice_id=turn_voice_hint,
                        output_audio_codec="mp3",
                        pace=configured_pace,
                        fallback_fn=synthesize_sarvam_tts,
                    )
                spoken_text = normalize_text_for_telephone_speech(seg_text, language=seg_lang) or seg_text
                return await synthesize_sarvam_tts(
                    spoken_text,
                    language=seg_lang,
                    voice_id=turn_voice_hint,
                    model=unified_cfg.model,
                    output_audio_codec="wav",
                    sample_rate=unified_cfg.sample_rate,
                    pace=unified_cfg.pace,
                    temperature=unified_cfg.temperature,
                    pitch=unified_cfg.pitch,
                    enable_preprocessing=False,
                )

        def _spawn_synth_task(seg_text: str, seg_lang: str) -> asyncio.Task:
            t = asyncio.create_task(_synthesize_segment(seg_text, seg_lang))
            synth_tasks.add(t)
            t.add_done_callback(synth_tasks.discard)
            return t

        spoken_segments: List[str] = []

        def _record_spoken_segment(seg_text: str) -> None:
            clean_seg = (seg_text or "").strip()
            if not clean_seg:
                return
            spoken_segments.append(clean_seg)
            if turn_playback_registry is not None and utterance_id in turn_playback_registry:
                turn_playback_registry[utterance_id]["sent_segments"].append(clean_seg)

        async def _ws_seg_iter(seg_lang: str) -> AsyncIterator[str]:
            while True:
                raw_seg = await ws_seg_queue.get()
                if raw_seg is None:
                    return
                spoken = normalize_text_for_telephone_speech(raw_seg, language=seg_lang) or raw_seg
                if spoken.strip():
                    clean_spoken = spoken.strip()
                    logger.info(
                        "VOICE_TTS_SPLIT path=ws_stream utt=%s chars=%d text=%r",
                        utterance_id,
                        len(clean_spoken),
                        clean_spoken,
                    )
                    yield clean_spoken

        async def _ws_bulbul_consumer(seg_lang: str) -> None:
            nonlocal ws_fallback_needed
            pcm_buf = bytearray()
            full_ws_pcm = bytearray()
            sample_rate = 22050
            min_wav_pcm_bytes = 22050  # ~500ms at 22050Hz 16-bit mono so audio joins stay smooth and gapless
            chunk_idx = 0
            ws_t0 = time.perf_counter()
            turn_voice_hint = _speaker_for_turn(seg_lang)
            used_speaker = turn_voice_hint or active_voice_id
            emitted_seg_cursor = 0

            async def _emit_pcm_wav(pcm_data: bytes) -> None:
                nonlocal chunk_idx, emitted_seg_cursor
                if is_cancelled() or not pcm_data:
                    return
                trimmed_pcm = trim_pcm_silence(
                    pcm_data,
                    sample_rate=sample_rate,
                    max_head_ms=35,
                    max_tail_ms=45,
                )
                wav_bytes = pcm_to_wav_bytes(trimmed_pcm or pcm_data, sample_rate=sample_rate)
                if tts_stats["first_audio_chunk_ms"] is None:
                    tts_stats["first_audio_chunk_ms"] = round(
                        (time.perf_counter() - turn_started_at) * 1000.0, 1
                    )
                tx_chunk_idx = int(tts_stats["chunk_count"])
                tts_stats["pcm_bytes_total"] += len(pcm_data)
                tts_stats["chunk_count"] += 1
                tts_stats["actual_provider"] = "sarvam"
                tts_stats["actual_voice_id"] = used_speaker
                tts_stats["total_tts_ms"] = round((time.perf_counter() - ws_t0) * 1000.0, 1)
                chunk_text_seg = ""
                if turn_playback_registry is not None and utterance_id in turn_playback_registry:
                    segs_list = turn_playback_registry[utterance_id]["sent_segments"]
                    if emitted_seg_cursor < len(segs_list):
                        chunk_text_seg = " ".join(segs_list[emitted_seg_cursor:])
                        emitted_seg_cursor = len(segs_list)
                logger.info(
                    "BARGE_DEBUG tts_chunk_tx ts_ms=%d utt_id=%s chunk_idx=%d pcm_bytes=%d playback_state=speaking",
                    int(time.time() * 1000),
                    utterance_id,
                    tx_chunk_idx,
                    len(pcm_data),
                )
                await safe_send(
                    {
                        "type": "tts_audio_chunk",
                        "conversation_id": str(conversation_id),
                        "utterance_id": utterance_id,
                        "turn_seq": turn_seq,
                        "chunk_index": tx_chunk_idx,
                        "text": chunk_text_seg,
                        "text_segment": chunk_text_seg,
                        "tts_provider": "sarvam",
                        "media_type": "audio/wav",
                        "voice_id": used_speaker,
                        "voice_name": None,
                        "sample_rate": sample_rate,
                        "tts_ms": round(tts_stats["total_tts_ms"], 1),
                        "first_audio_chunk_ms": tts_stats["first_audio_chunk_ms"],
                        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                        "language": resolved_lang_holder[0],
                        "conversation_state": "ASSISTANT_SPEAKING",
                        "state": "speaking",
                    }
                )
                chunk_idx += 1

            try:
                async for audio_bytes, _media_type, sp in stream_sarvam_tts_websocket(
                    _ws_seg_iter(seg_lang),
                    language=seg_lang,
                    voice_id=turn_voice_hint,
                    sample_rate=sample_rate,
                    output_audio_codec="linear16",
                    pace=bulbul_pace,
                    temperature=settings.TELEPHONY_TTS_TEMPERATURE,
                    pitch=settings.TELEPHONY_TTS_PITCH,
                    min_buffer_size=80,
                    max_chunk_length=250,
                ):
                    used_speaker = sp
                    if is_cancelled():
                        return
                    if not audio_bytes:
                        continue
                    usable = len(audio_bytes) - (len(audio_bytes) % 2)
                    if usable <= 0:
                        continue
                    pcm_buf.extend(audio_bytes[:usable])
                    full_ws_pcm.extend(audio_bytes[:usable])
                    if len(pcm_buf) >= min_wav_pcm_bytes:
                        await _emit_pcm_wav(bytes(pcm_buf))
                        pcm_buf.clear()

                if pcm_buf and not is_cancelled():
                    await _emit_pcm_wav(bytes(pcm_buf))
                    pcm_buf.clear()
                if full_ws_pcm and not is_cancelled() and turn_playback_registry is not None and utterance_id in turn_playback_registry:
                    ws_spoken_expected = " ".join(
                        str(s) for s in (turn_playback_registry[utterance_id].get("sent_segments") or []) if s
                    ).strip()
                    if ws_spoken_expected:
                        schedule_tts_stt_audit(
                            pcm_to_wav_bytes(bytes(full_ws_pcm), sample_rate=sample_rate),
                            ws_spoken_expected,
                            language=seg_lang,
                            media_type="audio/wav",
                            source="ws_stream",
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Browser WS Bulbul streaming failed (%s)", exc.__class__.__name__)
                if tts_stats["chunk_count"] == 0:
                    ws_fallback_needed = True
                else:
                    tts_stats["failed"] = True
                    tts_stats["failure_reason"] = getattr(exc, "message", str(exc))

        async def _tts_worker() -> None:
            while True:
                item = await tts_queue.get()
                try:
                    if item is None or is_cancelled():
                        return
                    chunk_idx, seg_text, synth_task = item
                    if not seg_text or tts_stats["failed"]:
                        if not synth_task.done():
                            synth_task.cancel()
                        continue
                    try:
                        tts_res = await synth_task
                        if effective_clone_id and tts_res.provider != "sarvam_voice_cloning":
                            tts_stats["cloned_fallback_used"] = True
                    except (SarvamTtsError, VoiceOrchestratorError, ValueError) as exc:
                        tts_stats["failed"] = True
                        tts_stats["failure_reason"] = getattr(exc, "message", str(exc))
                        await safe_send(
                            {
                                "type": "tts_fallback",
                                "utterance_id": utterance_id,
                                "turn_seq": turn_seq,
                                "reason": tts_stats["failure_reason"],
                                "fallback_provider": "browser",
                            }
                        )
                        continue

                    if is_cancelled():
                        return

                    seg_ms = float(tts_res.latency_ms or 0.0)
                    tts_stats["total_tts_ms"] += seg_ms
                    tts_stats["chunk_count"] += 1
                    tts_stats["actual_provider"] = tts_res.provider
                    tts_stats["actual_voice_id"] = tts_res.voice_id
                    if tts_stats["first_audio_chunk_ms"] is None:
                        tts_stats["first_audio_chunk_ms"] = round(
                            (time.perf_counter() - turn_started_at) * 1000.0, 1
                        )
                    await safe_send(
                        {
                            "type": "tts_audio_chunk",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "chunk_index": chunk_idx,
                            "text": seg_text,
                            "tts_provider": tts_res.provider,
                            "media_type": tts_res.media_type,
                            "voice_id": tts_res.voice_id,
                            "voice_name": (
                                effective_clone_name
                                if tts_res.provider == "sarvam_voice_cloning"
                                else None
                            ),
                            "sample_rate": tts_res.sample_rate,
                            "tts_ms": round(seg_ms, 1),
                            "first_audio_chunk_ms": tts_stats["first_audio_chunk_ms"],
                            "audio_base64": base64.b64encode(tts_res.audio_bytes).decode(
                                "ascii"
                            ),
                            "language": resolved_lang_holder[0],
                            "conversation_state": "ASSISTANT_SPEAKING",
                            "state": "speaking",
                        }
                    )
                finally:
                    tts_queue.task_done()

        async def _filler_watchdog() -> None:
            try:
                await asyncio.sleep(3.0)
                last_f_turn = int((call_memory or {}).get("last_filler_turn", -3))
                if (
                    is_cancelled()
                    or not use_server_sarvam
                    or effective_clone_id
                    or tts_stats["first_audio_chunk_ms"] is not None
                    or tts_stats["first_seg_has_reaction"]
                    or tts_stats["failed"]
                    or (turn_seq - last_f_turn) < 3
                    or os.getenv("PYTEST_CURRENT_TEST") is not None
                ):
                    return
                filler_lang = resolved_lang_holder[0]
                filler_hon = resolve_customer_honorific(
                    customer=customer_record, customer_name=customer_name
                )
                used_fillers = list((call_memory or {}).get("used_fillers") or [])
                f_chunks, f_text, f_cfg = get_cached_filler_wav_chunks(
                    language=filler_lang,
                    honorific=filler_hon,
                    voice_id=_speaker_for_turn(filler_lang),
                    used_fillers=used_fillers,
                )
                if not f_chunks and f_text:
                    f_chunks, f_text, f_cfg = await get_or_synth_filler_wav_chunks(
                        language=filler_lang,
                        honorific=filler_hon,
                        voice_id=_speaker_for_turn(filler_lang),
                        used_fillers=used_fillers,
                        use_ws_stream=True,
                    )
                if (
                    not f_chunks
                    or not f_text
                    or is_cancelled()
                    or tts_stats["first_audio_chunk_ms"] is not None
                    or tts_stats["first_seg_has_reaction"]
                ):
                    return
                f_ms = round((time.perf_counter() - turn_started_at) * 1000.0, 1)
                tts_stats["filler_used"] = True
                tts_stats["filler_ms"] = f_ms
                tts_stats["filler_text"] = f_text
                if call_memory is not None:
                    call_memory["last_filler_turn"] = turn_seq
                    uf = call_memory.setdefault("used_fillers", [])
                    if f_text not in uf:
                        uf.append(f_text)
                _record_spoken_segment(f_text)
                await safe_send(
                    {
                        "type": "ai_text_delta",
                        "conversation_id": str(conversation_id),
                        "utterance_id": utterance_id,
                        "turn_seq": turn_seq,
                        "delta": f_text,
                    }
                )
                for f_idx, f_wav in enumerate(f_chunks):
                    if is_cancelled() or tts_stats["first_audio_chunk_ms"] is not None:
                        break
                    await safe_send(
                        {
                            "type": "tts_audio_chunk",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "chunk_index": f"filler-{f_idx}",
                            "is_filler": True,
                            "text": f_text if f_idx == 0 else "",
                            "tts_provider": "sarvam",
                            "tts_model": f_cfg.model,
                            "media_type": "audio/wav",
                            "voice_id": f_cfg.speaker,
                            "voice_name": None,
                            "sample_rate": f_cfg.sample_rate,
                            "tts_ms": f_ms,
                            "first_audio_chunk_ms": f_ms,
                            "audio_base64": base64.b64encode(f_wav).decode("ascii"),
                            "language": filler_lang,
                            "conversation_state": "ASSISTANT_SPEAKING",
                            "state": "speaking",
                        }
                    )
            except asyncio.CancelledError:
                return
            except Exception:
                return

        if use_server_sarvam and not effective_clone_id and os.getenv("PYTEST_CURRENT_TEST") is None:
            filler_task = asyncio.create_task(_filler_watchdog())

        ws_tts_target_lang = resolved_language
        ws_preconnected = False
        if use_ws_bulbul_stream and (
            requested_language in SUPPORTED_LANGUAGES or bool(detected_code)
        ):
            ws_tts_task = asyncio.create_task(_ws_bulbul_consumer(ws_tts_target_lang))
            ws_preconnected = True
        elif use_server_sarvam and not use_ws_bulbul_stream:
            tts_worker_task = asyncio.create_task(_tts_worker())

        sentence_buf = ""
        next_chunk_idx = 0
        final_result: Optional[Dict[str, Any]] = None

        static_cached_streamed = False

        async def _iter_turn_events():
            if spec_events:
                for cached_ev in spec_events:
                    yield cached_ev
                return
            async for live_ev in stream_assistant_response(
                turn_db,
                query=user_text,
                history=history,
                customer_id=customer_scope_id,
                customer_name=customer_name,
                customer_record=customer_record,
                language_override=requested_language if requested_language == "Auto" else resolved_language,
                detected_code=detected_code,
                fallback_language=fallback_language,
                app_settings=app_settings,
                channel="web",
                identity_verified=(customer_scope_id is not None),
                call_memory=call_memory,
            ):
                yield live_ev

        async for ev in _iter_turn_events():
            if is_cancelled():
                return None

            ev_type = ev.get("event")
            if ev_type == "rag_ready":
                resolved_lang_holder[0] = ev["language"]
                if turn_playback_registry is not None and utterance_id in turn_playback_registry:
                    turn_playback_registry[utterance_id]["response_mode"] = ev.get("response_mode", "short")
                if use_ws_bulbul_stream and not ws_preconnected:
                    ws_tts_target_lang = ev["language"]
                    ws_tts_task = asyncio.create_task(_ws_bulbul_consumer(ws_tts_target_lang))
                await safe_send(
                    {
                        "type": "ai_stream_start",
                        "conversation_id": str(conversation_id),
                        "utterance_id": utterance_id,
                        "turn_seq": turn_seq,
                        "mode": ev["mode"],
                        "model": ev["model"],
                        "language": ev["language"],
                        "requested_language": requested_language,
                        "bcp47": ev["bcp47"],
                        "grounded": ev["grounded"],
                        "intent_route": ev.get("intent_route"),
                        "response_mode": ev.get("response_mode", "short"),
                        "call_stage": ev.get("call_stage", 6),
                        "stage_label": ev.get("stage_label", "STAGE_6_FREE_CONVERSATION"),
                        "customer_profile": ev.get("customer_profile"),
                        "used_chunks": ev.get("used_chunks", []),
                        "rag_used": ev.get("rag_used", False),
                        "general_knowledge_used": ev.get("general_knowledge_used", False),
                        "escalation_status": ev.get("escalation_status", "none"),
                        "rag_ms": ev["rag_ms"],
                        "tts_provider": planned_tts_provider,
                        "cloned_voice_active": bool(effective_clone_id),
                        "voice_id": effective_clone_id or _speaker_for_turn(ev["language"]),
                        "voice_name": effective_clone_name,
                        "speech_pace": effective_turn_pace,
                        "streamed_tts": use_server_sarvam,
                        "sources": [
                            {
                                "document_name": s["document_name"],
                                "chunk_index": s["chunk_index"],
                                "score": s["score"],
                            }
                            for s in ev["sources"]
                        ],
                    }
                )
                # Emit pre-cached context-fitting short reaction chunk immediately while Gemini generates
                if (
                    use_server_sarvam
                    and not effective_clone_id
                    and not tts_stats["failed"]
                    and ev.get("mode") != "gemini_faq_cache"
                    and not ev.get("is_cached_faq")
                    and int(ev.get("call_stage", 6)) >= 3
                    and ev.get("intent_route") not in {"polite_decline", "polite_busy", "greeting"}
                    and not str(ev.get("stage_label") or "").startswith(("ANNOYED_", "LINE_CHECK_", "BUYING_SIGNAL", "DEMO_"))
                    and os.getenv("PYTEST_CURRENT_TEST") is None
                    and tts_stats["first_audio_chunk_ms"] is None
                ):
                    react_hon = resolve_customer_honorific(
                        customer=customer_record, customer_name=customer_name
                    )
                    react_text = pick_context_reaction(
                        user_text=user_text,
                        language=ev["language"],
                        honorific=react_hon,
                        used_reactions=(call_memory or {}).get("used_reactions"),
                    )
                    if react_text:
                        r_chunks, r_cfg = get_cached_reaction_wav_chunks(
                            react_text,
                            language=ev["language"],
                            voice_id=_speaker_for_turn(ev["language"]),
                        )
                        if r_chunks:
                            if filler_task is not None and not filler_task.done():
                                filler_task.cancel()
                            tts_stats["reaction_prefix"] = react_text
                            tts_stats["first_seg_has_reaction"] = True
                            tts_stats["actual_provider"] = "sarvam"
                            tts_stats["actual_voice_id"] = r_cfg.speaker
                            tts_stats["first_audio_chunk_ms"] = round(
                                (time.perf_counter() - turn_started_at) * 1000.0, 1
                            )
                            if call_memory is not None:
                                ur = call_memory.setdefault("used_reactions", [])
                                if react_text not in ur:
                                    ur.append(react_text)
                            _record_spoken_segment(react_text)
                            await safe_send(
                                {
                                    "type": "ai_text_delta",
                                    "conversation_id": str(conversation_id),
                                    "utterance_id": utterance_id,
                                    "turn_seq": turn_seq,
                                    "delta": react_text,
                                }
                            )
                            for r_idx, r_wav in enumerate(r_chunks):
                                tts_stats["pcm_bytes_total"] += max(0, len(r_wav) - 44)
                                tts_stats["chunk_count"] += 1
                                await safe_send(
                                    {
                                        "type": "tts_audio_chunk",
                                        "conversation_id": str(conversation_id),
                                        "utterance_id": utterance_id,
                                        "turn_seq": turn_seq,
                                        "chunk_index": int(tts_stats["chunk_count"]) - 1,
                                        "is_reaction": True,
                                        "text_segment": react_text if r_idx == 0 else "",
                                        "audio_base64": base64.b64encode(r_wav).decode("ascii"),
                                        "audio_format": "wav",
                                        "mime_type": "audio/wav",
                                        "sample_rate": 22050,
                                        "language": ev["language"],
                                        "tts_provider": "sarvam",
                                        "tts_model": r_cfg.model,
                                        "voice_id": r_cfg.speaker,
                                        "pace": round(float(r_cfg.pace), 2),
                                        "first_audio_chunk_ms": tts_stats["first_audio_chunk_ms"],
                                    }
                                )
            elif ev_type == "delta":
                delta_text = ev["text"]
                if not use_server_sarvam:
                    _record_spoken_segment(delta_text)
                    await safe_send(
                        {
                            "type": "ai_text_delta",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "delta": delta_text,
                        }
                    )
                if next_chunk_idx == 0 and ev.get("cached_faq") and use_server_sarvam and not effective_clone_id and not tts_stats["failed"]:
                    s_chunks, s_cfg = get_cached_static_reply_wav_chunks(
                        delta_text,
                        language=resolved_lang_holder[0],
                        voice_id=_speaker_for_turn(resolved_lang_holder[0]),
                    )
                    if s_chunks:
                        static_cached_streamed = True
                        if filler_task is not None and not filler_task.done():
                            filler_task.cancel()
                        if tts_stats["first_audio_chunk_ms"] is None:
                            tts_stats["first_audio_chunk_ms"] = round(
                                (time.perf_counter() - turn_started_at) * 1000.0, 1
                            )
                        tts_stats["actual_provider"] = "sarvam"
                        tts_stats["actual_voice_id"] = s_cfg.speaker
                        tts_stats["total_tts_ms"] = tts_stats["first_audio_chunk_ms"]
                        _record_spoken_segment(delta_text)
                        await safe_send(
                            {
                                "type": "ai_text_delta",
                                "conversation_id": str(conversation_id),
                                "utterance_id": utterance_id,
                                "turn_seq": turn_seq,
                                "delta": delta_text,
                            }
                        )
                        for s_idx, wav_b in enumerate(s_chunks):
                            tts_stats["pcm_bytes_total"] += max(0, len(wav_b) - 44)
                            tts_stats["chunk_count"] += 1
                            next_chunk_idx += 1
                            await safe_send(
                                {
                                    "type": "tts_audio_chunk",
                                    "conversation_id": str(conversation_id),
                                    "utterance_id": utterance_id,
                                    "turn_seq": turn_seq,
                                    "chunk_index": s_idx,
                                    "text_segment": delta_text if s_idx == 0 else "",
                                    "audio_base64": base64.b64encode(wav_b).decode("ascii"),
                                    "audio_format": "wav",
                                    "mime_type": "audio/wav",
                                    "sample_rate": 22050,
                                    "language": resolved_lang_holder[0],
                                    "tts_provider": "sarvam",
                                    "tts_model": s_cfg.model,
                                    "voice_id": s_cfg.speaker,
                                    "pace": round(float(s_cfg.pace), 2),
                                    "first_audio_chunk_ms": tts_stats["first_audio_chunk_ms"],
                                }
                            )
                        continue
                if use_ws_bulbul_stream and not ws_fallback_needed and not tts_stats["failed"] and not static_cached_streamed:
                    sentence_buf += delta_text
                    while True:
                        seg, sentence_buf = extract_ready_tts_segment(
                            sentence_buf,
                            flush=False,
                            is_first_segment=(next_chunk_idx == 0),
                        )
                        if not seg:
                            break
                        if next_chunk_idx == 0:
                            if tts_stats["filler_used"] or tts_stats.get("reaction_prefix"):
                                seg = strip_leading_reaction(seg)
                            elif _REACTION_EXTRACT_RE.match(seg):
                                tts_stats["first_seg_has_reaction"] = True
                        if seg and (tts_stats["pcm_bytes_total"] / 44100.0) < 18.0:
                            _record_spoken_segment(seg)
                            await safe_send(
                                {
                                    "type": "ai_text_delta",
                                    "conversation_id": str(conversation_id),
                                    "utterance_id": utterance_id,
                                    "turn_seq": turn_seq,
                                    "delta": (" " + seg) if len(spoken_segments) > 1 else seg,
                                }
                            )
                            await ws_seg_queue.put(seg)
                            next_chunk_idx += 1
                elif use_server_sarvam and not use_ws_bulbul_stream and not tts_stats["failed"] and not static_cached_streamed:
                    sentence_buf += delta_text
                    while True:
                        seg, sentence_buf = extract_ready_tts_segment(
                            sentence_buf,
                            flush=False,
                            is_first_segment=(next_chunk_idx == 0),
                        )
                        if not seg:
                            break
                        if next_chunk_idx == 0:
                            if tts_stats["filler_used"] or tts_stats.get("reaction_prefix"):
                                seg = strip_leading_reaction(seg)
                            elif _REACTION_EXTRACT_RE.match(seg):
                                tts_stats["first_seg_has_reaction"] = True
                        if seg:
                            _record_spoken_segment(seg)
                            await safe_send(
                                {
                                    "type": "ai_text_delta",
                                    "conversation_id": str(conversation_id),
                                    "utterance_id": utterance_id,
                                    "turn_seq": turn_seq,
                                    "delta": (" " + seg) if len(spoken_segments) > 1 else seg,
                                }
                            )
                            synth_task = _spawn_synth_task(seg, resolved_lang_holder[0])
                            await tts_queue.put((next_chunk_idx, seg, synth_task))
                            next_chunk_idx += 1
                elif use_server_sarvam and (tts_stats["failed"] or ws_fallback_needed) and not static_cached_streamed:
                    _record_spoken_segment(delta_text)
                    await safe_send(
                        {
                            "type": "ai_text_delta",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "delta": delta_text,
                        }
                    )
            elif ev_type == "complete":
                final_result = ev
                break

        if is_cancelled() or final_result is None:
            return None

        if filler_task is not None and not filler_task.done():
            filler_task.cancel()

        # Flush any trailing sentence to TTS queue BEFORE finalizing canonical_spoken == history == UI transcript
        if use_ws_bulbul_stream:
            tail_seg, _ = extract_ready_tts_segment(sentence_buf, flush=True)
            if tail_seg and not ws_fallback_needed:
                if next_chunk_idx == 0:
                    if tts_stats["filler_used"] or tts_stats.get("reaction_prefix"):
                        tail_seg = strip_leading_reaction(tail_seg)
                    elif _REACTION_EXTRACT_RE.match(tail_seg):
                        tts_stats["first_seg_has_reaction"] = True
                if tail_seg and (tts_stats["pcm_bytes_total"] / 44100.0) < 18.0:
                    _record_spoken_segment(tail_seg)
                    await safe_send(
                        {
                            "type": "ai_text_delta",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "delta": (" " + tail_seg) if len(spoken_segments) > 1 else tail_seg,
                        }
                    )
                    await ws_seg_queue.put(tail_seg)
                    next_chunk_idx += 1
            await ws_seg_queue.put(None)
        elif use_server_sarvam and not tts_stats["failed"] and not static_cached_streamed:
            tail_seg, _ = extract_ready_tts_segment(sentence_buf, flush=True)
            if tail_seg:
                if next_chunk_idx == 0 and (tts_stats["filler_used"] or tts_stats.get("reaction_prefix")):
                    tail_seg = strip_leading_reaction(tail_seg)
                if tail_seg:
                    _record_spoken_segment(tail_seg)
                    await safe_send(
                        {
                            "type": "ai_text_delta",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "delta": (" " + tail_seg) if len(spoken_segments) > 1 else tail_seg,
                        }
                    )
                    synth_task = _spawn_synth_task(tail_seg, resolved_lang_holder[0])
                    await tts_queue.put((next_chunk_idx, tail_seg, synth_task))
                    next_chunk_idx += 1
            await tts_queue.put(None)
        elif use_server_sarvam and not static_cached_streamed:
            await tts_queue.put(None)

        canonical_spoken = " ".join(s for s in spoken_segments if s).strip()
        if canonical_spoken:
            final_result["text"] = canonical_spoken
            final_result["reply_words"] = len(canonical_spoken.split())

        if turn_playback_registry is not None and utterance_id in turn_playback_registry:
            turn_playback_registry[utterance_id]["full_text"] = final_result.get("text") or ""

        persist_task = asyncio.create_task(
            _persist_turn_messages(
                conversation_id=conversation_id,
                user_text=user_text,
                ai_text=final_result["text"],
                crm_patch=final_result.get("crm_patch"),
            )
        )
        if turn_playback_registry is not None and utterance_id in turn_playback_registry:
            turn_playback_registry[utterance_id]["persist_task"] = persist_task
            turn_playback_registry[utterance_id]["crm_patch"] = final_result.get("crm_patch")

        if use_ws_bulbul_stream:
            if ws_tts_task is not None:
                await ws_tts_task
                ws_tts_task = None
            if (
                ws_fallback_needed
                or (tts_stats["chunk_count"] == 0 and not tts_stats["failed"])
            ) and not is_cancelled() and final_result.get("text"):
                try:
                    tts_res = await _synthesize_segment(final_result["text"], resolved_lang_holder[0])
                    tts_stats["total_tts_ms"] += float(tts_res.latency_ms or 0.0)
                    tts_stats["chunk_count"] += 1
                    tts_stats["actual_provider"] = tts_res.provider
                    tts_stats["actual_voice_id"] = tts_res.voice_id
                    if tts_stats["first_audio_chunk_ms"] is None:
                        tts_stats["first_audio_chunk_ms"] = round((time.perf_counter() - turn_started_at) * 1000.0, 1)
                    await safe_send(
                        {
                            "type": "tts_audio_chunk",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "chunk_index": 0,
                            "text": final_result["text"],
                            "tts_provider": tts_res.provider,
                            "media_type": tts_res.media_type,
                            "voice_id": tts_res.voice_id,
                            "voice_name": None,
                            "sample_rate": tts_res.sample_rate,
                            "tts_ms": round(float(tts_res.latency_ms or 0.0), 1),
                            "first_audio_chunk_ms": tts_stats["first_audio_chunk_ms"],
                            "audio_base64": base64.b64encode(tts_res.audio_bytes).decode("ascii"),
                            "language": resolved_lang_holder[0],
                            "conversation_state": "ASSISTANT_SPEAKING",
                            "state": "speaking",
                        }
                    )
                except (SarvamTtsError, VoiceOrchestratorError, ValueError) as exc:
                    tts_stats["failed"] = True
                    tts_stats["failure_reason"] = getattr(exc, "message", str(exc))
                    await safe_send(
                        {
                            "type": "tts_fallback",
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "reason": tts_stats["failure_reason"],
                            "fallback_provider": "browser",
                        }
                    )

        if tts_worker_task is not None:
            await tts_worker_task
            tts_worker_task = None

        persisted_ai_id = await persist_task
        if turn_playback_registry is not None and utterance_id in turn_playback_registry:
            turn_playback_registry[utterance_id]["ai_msg_id"] = persisted_ai_id

        if is_cancelled():
            return None

        tts_ms_val = (
            round(tts_stats["total_tts_ms"], 1) if use_server_sarvam else None
        )
        total_ms = round((time.perf_counter() - turn_started_at) * 1000.0, 1)
        effective_tts_mode = (
            "browser"
            if (not use_server_sarvam or tts_stats["failed"])
            else (tts_stats["actual_provider"] or planned_tts_provider)
        )
        effective_voice_id = (
            tts_stats["actual_voice_id"]
            or (effective_clone_id if effective_tts_mode == "sarvam_voice_cloning" else active_voice_id)
        )

        reply_words = int(
            final_result.get("reply_words")
            or len((final_result.get("text") or "").split())
        )
        reply_audio_seconds = (
            round(float(tts_stats["pcm_bytes_total"]) / (22050.0 * 2.0), 2)
            if tts_stats["pcm_bytes_total"] > 0
            else round(reply_words / 3.0, 2)
        )
        if turn_playback_registry is not None and utterance_id in turn_playback_registry:
            turn_playback_registry[utterance_id]["reply_audio_seconds"] = reply_audio_seconds
        speech_end_to_first_audio_ms = (
            round(float(speech_silence_ms or 0.0) + float(tts_stats["first_audio_chunk_ms"]), 1)
            if tts_stats["first_audio_chunk_ms"] is not None
            else None
        )
        logger.info(
            "VOICE_TURN_METRICS conv_id=%s utt_id=%s lang=%s mode=%s response_mode=%s call_stage=%s stage_label=%s route=%s rag_used=%s gen_used=%s escalation=%s tts_provider=%s tts_model=%s speaker=%s pace=%s reply_words=%s reply_audio_s=%s filler=%s filler_text=%s filler_ms=%s reaction_prefix=%s spec_hit=%s speech_end_to_first_audio_ms=%s cloned_fallback=%s transcript_ready_ms=%s rag_ms=%s llm_first_token_ms=%s llm_ms=%s first_audio_chunk_ms=%s tts_ms=%s total_ms=%s",
            conversation_id,
            utterance_id,
            final_result["language"],
            final_result["mode"],
            final_result.get("response_mode", "short"),
            final_result.get("call_stage", 6),
            final_result.get("stage_label", "STAGE_6_FREE_CONVERSATION"),
            final_result.get("intent_route"),
            final_result.get("rag_used"),
            final_result.get("general_knowledge_used"),
            final_result.get("escalation_status"),
            effective_tts_mode,
            unified_cfg.model,
            mask_voice_id(effective_voice_id),
            effective_turn_pace,
            reply_words,
            reply_audio_seconds,
            tts_stats["filler_used"],
            tts_stats.get("filler_text"),
            tts_stats["filler_ms"],
            tts_stats.get("reaction_prefix"),
            speculative_hit,
            speech_end_to_first_audio_ms,
            tts_stats["cloned_fallback_used"],
            stt_ms,
            final_result.get("rag_ms"),
            final_result.get("llm_first_token_ms"),
            final_result.get("llm_ms"),
            tts_stats["first_audio_chunk_ms"],
            tts_ms_val,
            total_ms,
        )

        await safe_send(
            {
                "type": "ai_response",
                "conversation_id": str(conversation_id),
                "utterance_id": utterance_id,
                "turn_seq": turn_seq,
                "text": final_result["text"],
                "reply_words": reply_words,
                "reply_audio_seconds": reply_audio_seconds,
                "mode": final_result["mode"],
                "response_mode": final_result.get("response_mode", "short"),
                "call_stage": final_result.get("call_stage", 6),
                "stage_label": final_result.get("stage_label", "STAGE_6_FREE_CONVERSATION"),
                "customer_profile": final_result.get("customer_profile"),
                "call_state": final_result.get("call_state"),
                "crm_patch": final_result.get("crm_patch"),
                "call_ended": bool(final_result.get("call_ended")),
                "used_chunks": final_result.get("used_chunks", []),
                "model": final_result.get("model"),
                "tts_model": unified_cfg.model,
                "grounded": final_result.get("grounded", False),
                "intent_route": final_result.get("intent_route"),
                "rag_used": final_result.get("rag_used", False),
                "general_knowledge_used": final_result.get("general_knowledge_used", False),
                "escalation_status": final_result.get("escalation_status", "none"),
                "language": final_result["language"],
                "requested_language": requested_language,
                "bcp47": final_result["bcp47"],
                "total_chunks_searched": final_result["total_chunks_searched"],
                "sources": [
                    {
                        "document_name": s["document_name"],
                        "chunk_index": s["chunk_index"],
                        "score": s["score"],
                    }
                    for s in final_result["sources"]
                ],
                "metrics": {
                    "stt_ms": stt_ms,
                    "transcript_ready_ms": stt_ms,
                    "rag_ms": final_result.get("rag_ms"),
                    "llm_first_token_ms": final_result.get("llm_first_token_ms"),
                    "llm_ms": final_result.get("llm_ms"),
                    "first_audio_chunk_ms": tts_stats["first_audio_chunk_ms"],
                    "speech_end_to_first_audio_ms": speech_end_to_first_audio_ms,
                    "reply_delay_ms": speech_end_to_first_audio_ms,
                    "reaction_prefix": tts_stats.get("reaction_prefix"),
                    "speculative_hit": speculative_hit,
                    "filler_used": tts_stats["filler_used"],
                    "filler_text": tts_stats.get("filler_text"),
                    "filler_ms": tts_stats["filler_ms"],
                    "tts_ms": tts_ms_val,
                    "total_ms": total_ms,
                    "reply_words": reply_words,
                    "reply_audio_seconds": reply_audio_seconds,
                },
                "tts_provider": effective_tts_mode,
                "voice_id": effective_voice_id,
                "voice_name": (
                    effective_clone_name
                    if effective_tts_mode == "sarvam_voice_cloning"
                    else None
                ),
                "cloned_voice_active": effective_tts_mode == "sarvam_voice_cloning",
                "cloned_fallback_used": tts_stats["cloned_fallback_used"],
                "speech_pace": effective_turn_pace,
                "streamed_tts": use_server_sarvam and not tts_stats["failed"],
                "tts_chunk_count": tts_stats["chunk_count"],
                "state": "speaking",
                "conversation_state": "ASSISTANT_SPEAKING",
            }
        )

        if use_server_sarvam and not tts_stats["failed"]:
            await safe_send(
                {
                    "type": "tts_stream_end",
                    "conversation_id": str(conversation_id),
                    "utterance_id": utterance_id,
                    "turn_seq": turn_seq,
                    "chunk_count": tts_stats["chunk_count"],
                    "tts_provider": effective_tts_mode,
                    "voice_id": effective_voice_id,
                    "first_audio_chunk_ms": tts_stats["first_audio_chunk_ms"],
                    "tts_ms": tts_ms_val,
                    "total_ms": total_ms,
                    "conversation_state": "ASSISTANT_SPEAKING",
                }
            )
        return final_result["language"]
    except VoiceOrchestratorError as exc:
        recoverable = exc.code in _RECOVERABLE_LLM_ERROR_CODES
        logger.warning(
            "WS streaming turn failed conv_id=%s utt_id=%s request_id=%s model=%s status=%s reason=%s latency_ms=%s code=%s",
            conversation_id,
            utterance_id,
            getattr(exc, "request_id", None),
            getattr(exc, "model", None) or settings.GEMINI_MODEL,
            getattr(exc, "status_code", None),
            getattr(exc, "failure_reason", None) or exc.code.lower(),
            getattr(exc, "latency_ms", None),
            exc.code,
        )
        if not is_cancelled():
            await safe_send(
                {
                    "type": "error",
                    "code": exc.code,
                    "message": exc.message,
                    "status_code": getattr(exc, "status_code", None),
                    "request_id": getattr(exc, "request_id", None),
                    "model": getattr(exc, "model", None) or settings.GEMINI_MODEL,
                    "failure_reason": getattr(exc, "failure_reason", None),
                    "latency_ms": getattr(exc, "latency_ms", None),
                    "fallback_text": getattr(exc, "fallback_text", None),
                    "language": getattr(exc, "language", None) or resolved_lang_holder[0],
                    "tts_provider": active_tts_provider,
                    "voice_id": active_voice_id,
                    "state": "listening" if recoverable else "error",
                    "conversation_state": "LISTENING" if recoverable else "ERROR",
                    "recoverable": recoverable,
                    "utterance_id": utterance_id,
                    "turn_seq": turn_seq,
                }
            )
        return None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception(
            "WS streaming unexpected error conv_id=%s utt_id=%s type=%s",
            conversation_id,
            utterance_id,
            exc.__class__.__name__,
        )
        if not is_cancelled():
            await safe_send(
                {
                    "type": "error",
                    "code": "VOICE_TURN_FAILED",
                    "message": "Unable to generate a response right now. Please try again.",
                    "state": "listening",
                    "conversation_state": "LISTENING",
                    "recoverable": True,
                    "utterance_id": utterance_id,
                    "turn_seq": turn_seq,
                }
            )
        return None
    finally:
        if filler_task is not None and not filler_task.done():
            filler_task.cancel()
            try:
                await filler_task
            except (asyncio.CancelledError, Exception):
                pass
        for stask in list(synth_tasks):
            if not stask.done():
                stask.cancel()
        if ws_tts_task is not None and not ws_tts_task.done():
            ws_tts_task.cancel()
            try:
                await ws_tts_task
            except (asyncio.CancelledError, Exception):
                pass
        if tts_worker_task is not None and not tts_worker_task.done():
            tts_worker_task.cancel()
            try:
                await tts_worker_task
            except (asyncio.CancelledError, Exception):
                pass
        turn_db.close()


@ws_router.websocket("/ws/voice")
async def voice_websocket_endpoint(websocket: WebSocket) -> None:
    """Real-time WebSocket endpoint supporting continuous voice, streaming LLM/TTS, barge-in, and persistence."""
    await websocket.accept()

    if SessionLocal is None:
        await websocket.send_json(
            {
                "type": "error",
                "code": "DATABASE_NOT_CONFIGURED",
                "message": "PostgreSQL is not configured. Set DATABASE_URL in backend/.env.",
            }
        )
        await websocket.close(code=1011)
        return

    db: Session = SessionLocal()
    conversation_id: Optional[uuid.UUID] = None
    bytes_received = 0
    audio_buffer = bytearray()
    audio_overflow = False
    active_audio_mime = "audio/webm"
    active_audio_sample_rate = 16000
    live_stt_sess: Optional[SarvamStreamingSttSession] = None
    live_stt_connect_task: Optional[asyncio.Task] = None
    live_stt_backlog: list[bytes] = []
    live_stt_failed = False
    continuous_stt_mode = False
    continuous_pcm_ring = bytearray()
    active_playback_utt_id: Optional[str] = None
    turn_playback_registry: Dict[str, Dict[str, Any]] = {}
    stt_vad_speech_started_at: Optional[float] = None
    barge_in_active_for_utt: Optional[str] = None
    backchannel_sent_for_utt: Optional[str] = None
    spec_pregen_task: Optional[asyncio.Task] = None
    spec_pregen_text: str = ""
    spec_pregen_events: List[Dict[str, Any]] = []
    spec_pregen_memory: Optional[Dict[str, Any]] = None
    current_utterance_partials: List[str] = []
    current_utterance_spec_count: int = 0
    last_audio_end_at: float = 0.0
    last_pb_voice_rx_at: float = 0.0
    last_submitted_user_text: str = ""

    def _merge_stt_fragments(fragments: List[str]) -> str:
        return merge_stt_fragments(fragments)

    def _cancel_speculative_pregen() -> None:
        nonlocal spec_pregen_task, spec_pregen_text, spec_pregen_events, spec_pregen_memory
        if spec_pregen_task is not None and not spec_pregen_task.done():
            spec_pregen_task.cancel()
        spec_pregen_task = None
        spec_pregen_text = ""
        spec_pregen_events = []
        spec_pregen_memory = None

    async def _close_live_stt() -> None:
        nonlocal live_stt_sess, live_stt_connect_task, live_stt_failed
        live_stt_backlog.clear()
        live_stt_failed = False
        if live_stt_connect_task is not None and not live_stt_connect_task.done():
            live_stt_connect_task.cancel()
            try:
                await live_stt_connect_task
            except (asyncio.CancelledError, Exception):
                pass
        live_stt_connect_task = None
        if live_stt_sess is not None:
            try:
                await live_stt_sess.__aexit__(None, None, None)
            except Exception:
                pass
            live_stt_sess = None
    ws_send_lock = asyncio.Lock()
    active_turn_task: Optional[asyncio.Task] = None
    active_utterance_id: Optional[str] = None
    active_audio_utterance_id: Optional[str] = None
    turn_seq = 0
    call_memory: Dict[str, Any] = {
        "stage": 6,
        "awaiting_callback_time": False,
        "demo_state": "idle",
        "demo_offered": False,
        "features_explained_count": 0,
        "demo_booking": {},
        "customer_phone": None,
        "used_reactions": [],
        "used_fillers": [],
        "used_questions": [],
        "last_filler_turn": -3,
        "explain_parts_covered": [],
        "call_state": {
            "enquiry_confirmed": None,
            "free_now": None,
            "callback_time": None,
            "demo_status": "not_offered",
            "demo_datetime": None,
            "plan_interest": None,
            "purchase_intent": "none",
            "name": None,
            "phone_confirmed": False,
            "last_question_asked": None,
            "call_language": None,
            "phrases_used": [],
        },
    }
    cancelled_utterance_ids: Set[str] = set()
    cancelled_order: Deque[str] = deque(maxlen=200)
    processed_utterance_ids: Set[str] = set()
    processed_order: Deque[str] = deque(maxlen=200)

    def _track_cancelled(utt_id: Optional[str]) -> None:
        if not utt_id or utt_id in cancelled_utterance_ids:
            return
        if len(cancelled_order) == cancelled_order.maxlen and cancelled_order:
            evicted = cancelled_order.popleft()
            cancelled_utterance_ids.discard(evicted)
        cancelled_order.append(utt_id)
        cancelled_utterance_ids.add(utt_id)

    def _track_processed(utt_id: str) -> bool:
        """Return True if utterance_id is new; False if duplicate."""
        if utt_id in processed_utterance_ids or utt_id in cancelled_utterance_ids:
            return False
        if len(processed_order) == processed_order.maxlen and processed_order:
            evicted = processed_order.popleft()
            processed_utterance_ids.discard(evicted)
        processed_order.append(utt_id)
        processed_utterance_ids.add(utt_id)
        return True

    async def safe_send(payload_data: Dict[str, Any]) -> bool:
        async with ws_send_lock:
            try:
                await websocket.send_json(payload_data)
                return True
            except Exception:
                return False

    async def cancel_active_turn(
        reason: str = "interrupted",
        played_text_override: Optional[str] = None,
    ) -> Optional[str]:
        nonlocal active_turn_task, active_utterance_id, active_playback_utt_id
        prev_id = active_utterance_id or active_playback_utt_id
        if active_utterance_id:
            _track_cancelled(active_utterance_id)
        if active_playback_utt_id:
            _track_cancelled(active_playback_utt_id)
        if active_turn_task is not None and not active_turn_task.done():
            active_turn_task.cancel()
            try:
                await active_turn_task
            except (asyncio.CancelledError, Exception):
                pass
        active_turn_task = None
        active_utterance_id = None
        active_playback_utt_id = None
        if prev_id and reason in {"barge_in", "client_interrupt", "stt_partial_2words", "vad_400ms", "superseded_by_audio_end"}:
            rec = turn_playback_registry.get(prev_id)
            if rec is not None and not rec.get("interrupted"):
                rec["interrupted"] = True
                played = (played_text_override or "").strip()
                if not played and rec.get("sent_segments"):
                    played = " ".join(s for s in rec["sent_segments"] if s).strip()
                if not played and rec.get("full_text"):
                    played = str(rec["full_text"]).split(".")[0].strip()

                p_task = rec.get("persist_task")
                if p_task is not None and rec.get("ai_msg_id") is None:
                    try:
                        rec["ai_msg_id"] = await asyncio.wait_for(asyncio.shield(p_task), timeout=1.5)
                    except Exception:
                        pass

                if rec.get("ai_msg_id") is not None:
                    await asyncio.to_thread(
                        _update_interrupted_history_sync,
                        conversation_id=conversation.id,
                        ai_msg_id=rec.get("ai_msg_id"),
                        played_text=played,
                    )
                elif rec.get("user_text"):
                    marked = f"{played} [interrupted]" if played else "[interrupted]"
                    rec["ai_msg_id"] = await asyncio.to_thread(
                        _persist_turn_messages_db_sync,
                        conversation_id=conversation.id,
                        user_text=rec["user_text"],
                        ai_text=marked,
                        crm_patch=rec.get("crm_patch"),
                    )
        return prev_id

    async def _trigger_barge_in(
        *,
        reason: str,
        partial_text: Optional[str] = None,
        played_text: Optional[str] = None,
        played_ms: Optional[float] = None,
    ) -> Optional[str]:
        nonlocal barge_in_active_for_utt
        target_utt = active_utterance_id or active_playback_utt_id
        if not target_utt or barge_in_active_for_utt == target_utt:
            return None
        if reason in {"stt_partial_2words", "vad_400ms"}:
            rec = turn_playback_registry.get(target_utt) or {}
            rec_mode = str(rec.get("response_mode") or "short")
            rec_dur = rec.get("reply_audio_seconds")
            is_short_turn = (rec_mode == "micro") or (
                rec_mode == "short" and (rec_dur is None or float(rec_dur) <= 3.2)
            )
            if is_short_turn:
                logger.info(
                    "BARGE_DEBUG ignore_short_turn_barge_in ts_ms=%d utt_id=%s reason=%s mode=%s dur_s=%s",
                    int(time.time() * 1000),
                    target_utt,
                    reason,
                    rec_mode,
                    rec_dur,
                )
                return None
        barge_in_active_for_utt = target_utt
        logger.info(
            "BARGE_DEBUG barge_in_triggered ts_ms=%d utt_id=%s reason=%s partial=%r played_ms=%s",
            int(time.time() * 1000),
            target_utt,
            reason,
            partial_text,
            played_ms,
        )
        # Stop active generation/streaming immediately (< 1ms), notify client first, then flush DB history
        _track_cancelled(target_utt)
        if active_turn_task is not None and not active_turn_task.done():
            active_turn_task.cancel()
        if continuous_pcm_ring and not audio_buffer:
            audio_buffer.extend(continuous_pcm_ring)
            continuous_pcm_ring.clear()
        await safe_send(
            {
                "type": "barge_in",
                "state": "listening",
                "conversation_state": "USER_SPEAKING",
                "utterance_id": target_utt,
                "reason": reason,
                "partial_text": partial_text,
            }
        )
        cancelled_prev = await cancel_active_turn(reason=reason, played_text_override=played_text)
        return target_utt or cancelled_prev

    async def _on_live_stt_partial(partial_text: str) -> None:
        nonlocal spec_pregen_task, spec_pregen_text, spec_pregen_memory, current_utterance_spec_count
        real_w = _count_real_barge_in_words(partial_text)
        is_pb = bool(active_utterance_id or active_playback_utt_id)
        if is_pb:
            now_pc = time.perf_counter()
            clean_part_norm = " ".join((partial_text or "").strip().split()).strip(".,!?। ").lower()
            prev_sub_norm = " ".join((last_submitted_user_text or "").strip().split()).lower()
            within_post_end_guard = (
                last_audio_end_at > 0.0
                and (now_pc - last_audio_end_at) < 2.0
                and (stt_vad_speech_started_at is None or stt_vad_speech_started_at <= last_audio_end_at)
            )
            no_post_end_rx = (
                last_audio_end_at > 0.0
                and (now_pc - last_audio_end_at) < 3.5
                and last_pb_voice_rx_at <= last_audio_end_at
            )
            matches_submitted = bool(clean_part_norm and prev_sub_norm and clean_part_norm in prev_sub_norm)
            if within_post_end_guard or no_post_end_rx or (matches_submitted and last_audio_end_at > 0.0 and (now_pc - last_audio_end_at) < 2.5):
                logger.info(
                    "BARGE_DEBUG ignore_stale_partial ts_ms=%d text=%r since_audio_end_ms=%.1f matches_prev=%s no_post_rx=%s",
                    int(time.time() * 1000),
                    partial_text,
                    (now_pc - last_audio_end_at) * 1000.0,
                    matches_submitted,
                    no_post_end_rx,
                )
                return
        logger.info(
            "BARGE_DEBUG stt_partial ts_ms=%d text=%r real_words=%d playback_active=%s utt_id=%s",
            int(time.time() * 1000),
            partial_text,
            real_w,
            is_pb,
            active_utterance_id or active_playback_utt_id,
        )
        await safe_send(
            {
                "type": "stt_partial",
                "text": partial_text,
                "real_words": real_w,
                "utterance_id": active_audio_utterance_id,
            }
        )
        if is_pb:
            if real_w >= 2:
                await _trigger_barge_in(reason="stt_partial_2words", partial_text=partial_text)
            elif _is_short_backchannel_ack(partial_text):
                logger.info(
                    "BARGE_DEBUG ignore_short_ack ts_ms=%d text=%r playback_active=True",
                    int(time.time() * 1000),
                    partial_text,
                )
        elif active_audio_utterance_id:
            clean_seg = " ".join((partial_text or "").strip().split())
            if clean_seg:
                seg_norm = clean_seg.lower().strip(".,!?। ")
                cur_joined_low = " ".join(current_utterance_partials).lower()
                if current_utterance_partials and seg_norm.startswith(
                    current_utterance_partials[-1].lower().strip(".,!?। ")
                ):
                    current_utterance_partials[-1] = clean_seg
                elif seg_norm and seg_norm not in cur_joined_low:
                    current_utterance_partials.append(clean_seg)
            if (
                real_w >= 2
                and current_utterance_spec_count < 2
                and os.getenv("PYTEST_CURRENT_TEST") is None
                and SessionLocal is not None
            ):
                clean_p = _merge_stt_fragments(current_utterance_partials) or clean_seg
                if clean_p and clean_p != spec_pregen_text:
                    _schedule_speculative_pregen(clean_p, delay_s=0.38)

    def _schedule_speculative_pregen(clean_p: str, delay_s: float = 0.38) -> None:
        nonlocal spec_pregen_task, spec_pregen_text, spec_pregen_memory, current_utterance_spec_count
        if (
            not clean_p
            or clean_p == spec_pregen_text
            or current_utterance_spec_count >= 2
            or (active_utterance_id or active_playback_utt_id)
            or os.getenv("PYTEST_CURRENT_TEST") is not None
            or SessionLocal is None
        ):
            return
        spec_last_q = ((call_memory.get("call_state") or {}).get("last_question_asked")) if call_memory else None
        spec_halluc, _ = detect_stt_hallucination(clean_p, last_question_asked=spec_last_q)
        if spec_halluc:
            _cancel_speculative_pregen()
            return
        _cancel_speculative_pregen()
        spec_pregen_text = clean_p
        spec_call_mem = copy.deepcopy(call_memory)
        spec_pregen_memory = spec_call_mem

        async def _run_speculative_partial(p_query: str, p_mem: Dict[str, Any], wait_s: float) -> None:
            nonlocal spec_pregen_events, current_utterance_spec_count
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            if (
                p_query != spec_pregen_text
                or (active_utterance_id or active_playback_utt_id)
                or SessionLocal is None
            ):
                return
            current_utterance_spec_count += 1
            with SessionLocal() as s_db:
                s_settings = SettingsService(s_db).get_cached_default()
                s_hist = (
                    session_memory.get_compact_history(
                        str(conversation.id), recent_turns=6
                    )
                    if s_settings.memory_enabled
                    else []
                )
                s_lang_info = analyze_multilingual_turn(
                    p_query,
                    requested_language=language_mode,
                    detected_code=None,
                    fallback_language=last_resolved_language,
                )
                collected: List[Dict[str, Any]] = []
                async for sev in stream_assistant_response(
                    s_db,
                    query=p_query,
                    history=s_hist,
                    customer_id=customer_scope_id,
                    customer_name=customer.name if customer else None,
                    customer_record=customer,
                    language_override=language_mode if language_mode == "Auto" else s_lang_info["response_language"],
                    detected_code=None,
                    fallback_language=last_resolved_language,
                    app_settings=s_settings,
                    channel="web",
                    identity_verified=(customer_scope_id is not None),
                    call_memory=p_mem,
                    skip_llm_profile_extract=True,
                ):
                    collected.append(sev)
                if p_query == spec_pregen_text:
                    spec_pregen_events = collected

        spec_pregen_task = asyncio.create_task(_run_speculative_partial(clean_p, spec_call_mem, delay_s))

    async def _on_live_stt_vad(signal_type: str) -> None:
        nonlocal stt_vad_speech_started_at
        sig_u = (signal_type or "").upper()
        is_pb = bool(active_utterance_id or active_playback_utt_id)
        logger.info(
            "BARGE_DEBUG stt_vad ts_ms=%d signal=%s playback_active=%s",
            int(time.time() * 1000),
            sig_u,
            is_pb,
        )
        if "START" in sig_u:
            stt_vad_speech_started_at = time.perf_counter()
        elif "END" in sig_u:
            stt_vad_speech_started_at = None
            if (
                not is_pb
                and active_audio_utterance_id
                and current_utterance_partials
                and current_utterance_spec_count < 1
            ):
                clean_p = _merge_stt_fragments(current_utterance_partials)
                if _count_real_barge_in_words(clean_p) >= 2:
                    _schedule_speculative_pregen(clean_p, delay_s=0.05)

    async def _ensure_live_stt_session(sample_rate: int = 16000) -> None:
        nonlocal live_stt_sess, live_stt_connect_task, live_stt_failed
        if (
            live_stt_sess is not None
            and live_stt_sess.is_alive
            and not live_stt_failed
        ):
            return
        if live_stt_connect_task is not None and not live_stt_connect_task.done():
            return
        if (
            transcribe_sarvam_audio is not _ORIG_TRANSCRIBE_SARVAM
            or not bool((settings.SARVAM_API_KEY or "").strip())
            or os.getenv("PYTEST_CURRENT_TEST") is not None
        ):
            return

        async def _open_live_browser_stt() -> None:
            nonlocal live_stt_sess, live_stt_failed
            try:
                sess = SarvamStreamingSttSession(
                    language=language_mode,
                    sample_rate=sample_rate,
                    input_audio_codec="pcm_s16le",
                    high_vad_sensitivity=True,
                    on_partial=_on_live_stt_partial,
                    on_vad_signal=_on_live_stt_vad,
                )
                await sess.__aenter__()
                live_stt_sess = sess
                while live_stt_backlog:
                    pending = live_stt_backlog.pop(0)
                    await sess.send_audio(
                        pending,
                        encoding="audio/wav",
                        sample_rate=sample_rate,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                live_stt_failed = True
                live_stt_backlog.clear()

        live_stt_failed = False
        live_stt_connect_task = asyncio.create_task(_open_live_browser_stt())

    try:
        auth_user, auth_err_code, auth_err_msg = authenticate_websocket_user(websocket, db)
        if auth_user is None:
            await safe_send(
                {
                    "type": "error",
                    "code": auth_err_code or "UNAUTHORIZED",
                    "message": auth_err_msg or "Authentication required.",
                }
            )
            await websocket.close(code=4401)
            return

        query_params = websocket.query_params
        app_settings = SettingsService(db).get_or_create_default()
        stream_enabled = (query_params.get("stream") or "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        text_only_session = (query_params.get("text_only") or "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        greet_enabled = (query_params.get("greet") or "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        raw_dir = (query_params.get("call_direction") or query_params.get("direction") or "inbound").strip().lower()
        call_direction = "outbound" if raw_dir in {"outbound", "outgoing"} else "inbound"
        active_voice_id = (query_params.get("voice_id") or "").strip() or None
        session_started_monotonic = time.monotonic()

        tts_status_meta = get_sarvam_tts_status(db=db)
        cloned_active = bool(tts_status_meta.get("cloned_voice_active"))
        requested_tts = (query_params.get("tts_provider") or "").strip().lower()
        if cloned_active and tts_status_meta["ready"]:
            # Enforce personal cloned voice consistency even if client started in default browser state
            active_tts_provider = "sarvam"
        else:
            active_tts_provider = (
                requested_tts
                if requested_tts in {"sarvam", "browser"}
                else ("sarvam" if tts_status_meta["ready"] else "browser")
            )
            if active_tts_provider == "sarvam" and not tts_status_meta["ready"]:
                active_tts_provider = "browser"

        try:
            language_mode = validate_language(
                query_params.get("language") or app_settings.language,
                allow_auto=True,
            )
        except VoiceOrchestratorError as exc:
            await safe_send({"type": "error", "code": exc.code, "message": exc.message})
            language_mode = "English"

        last_resolved_language = (
            language_mode if language_mode in SUPPORTED_LANGUAGES else "Telugu"
        )
        # Resolve ONE canonical speaker at session start so pitch/voice never switches mid-call
        requested_speaker = (query_params.get("voice_id") or "").strip() or None
        if language_mode == "Auto":
            active_voice_id = resolve_sarvam_speaker("Telugu", requested_speaker or settings.SARVAM_TTS_SPEAKER_TE)
        else:
            active_voice_id = resolve_sarvam_speaker(last_resolved_language, requested_speaker)

        conv_service = ConversationService(db)
        requested_conv_id = query_params.get("conversation_id")
        resumed = False
        conversation = None
        reloaded_messages = []

        # Reopen existing conversation or reconnect seamlessly with full PostgreSQL context
        if requested_conv_id:
            try:
                existing_conv = conv_service.get_conversation(
                    uuid.UUID(requested_conv_id), include_relations=True
                )
                if (
                    auth_user.role != "ADMIN"
                    and existing_conv.customer_id != auth_user.customer_id
                ):
                    record_audit_event(
                        db,
                        action="ACCESS_DENIED",
                        status="denied",
                        user=auth_user,
                        resource_type="conversation",
                        resource_id=str(existing_conv.id),
                        detail="Cross-customer WebSocket resume denied.",
                        ip_address=websocket.client.host if websocket.client else None,
                    )
                    await safe_send(
                        {
                            "type": "error",
                            "code": "FORBIDDEN",
                            "message": "Access denied to another customer's conversation.",
                        }
                    )
                    await websocket.close(code=4403)
                    return

                persist_lang = (
                    existing_conv.language
                    if language_mode == "Auto"
                    and existing_conv.language in SUPPORTED_LANGUAGES
                    else last_resolved_language
                )
                conversation = conv_service.update_conversation(
                    existing_conv.id,
                    ConversationUpdate(status="listening", language=persist_lang),
                )
                last_resolved_language = persist_lang
                resumed = True
                reloaded_messages = [
                    {
                        "id": str(m.id),
                        "speaker": "Customer" if m.speaker == "customer" else "MyShopzzy AI",
                        "text": m.content,
                        "timestamp": m.recorded_at.strftime("%I:%M %p"),
                    }
                    for m in existing_conv.messages
                ]
                session_memory.clear(str(conversation.id))
                for m in existing_conv.messages[-app_settings.memory_window_turns * 2 :]:
                    session_memory.append_turn(
                        str(conversation.id),
                        role="customer" if m.speaker == "customer" else "ai",
                        content=m.content,
                        ttl_minutes=app_settings.redis_session_ttl_mins,
                        max_turns=app_settings.memory_window_turns,
                    )
            except Exception:
                conversation = None

        if conversation is None:
            requested_cust_id = query_params.get("customer_id")
            if auth_user.role != "ADMIN":
                if (
                    requested_cust_id
                    and auth_user.customer_id
                    and requested_cust_id != str(auth_user.customer_id)
                ):
                    await safe_send(
                        {
                            "type": "error",
                            "code": "FORBIDDEN",
                            "message": "Customers can only start voice sessions for their own profile.",
                        }
                    )
                    await websocket.close(code=4403)
                    return
                customer_target_id = (
                    str(auth_user.customer_id) if auth_user.customer_id else None
                )
            else:
                customer_target_id = requested_cust_id

            customer = _resolve_or_create_visitor(db, customer_target_id)
            conversation = conv_service.create_conversation(
                ConversationCreate(
                    customer_id=customer.id,
                    channel="web_chat" if text_only_session else "web_voice",
                    status="listening",
                    language=last_resolved_language,
                    enquiry_category=customer.enquiry_category or ("Text Chat" if text_only_session else "Voice Assistant"),
                )
            )
        else:
            customer = CustomerRepository(db).get_by_id(conversation.customer_id)

        conversation_id = conversation.id
        customer_scope_id = (
            conversation.customer_id if auth_user.role != "ADMIN" else None
        )
        if customer is not None and customer.phone:
            call_memory["customer_phone"] = customer.phone

        await safe_send(
            {
                "type": "session_started",
                "conversation_id": str(conversation.id),
                "customer_id": str(conversation.customer_id),
                "user": {
                    "id": str(auth_user.id),
                    "email": auth_user.email,
                    "role": auth_user.role,
                    "customer_id": str(auth_user.customer_id)
                    if auth_user.customer_id
                    else None,
                },
                "resumed": resumed,
                "messages": reloaded_messages,
                "memory_backend": session_memory.backend_name,
                "llm": get_llm_status(),
                "stt": get_sarvam_stt_status(),
                "tts": tts_status_meta,
                "tts_provider": "sarvam_voice_cloning" if cloned_active and tts_status_meta["ready"] else active_tts_provider,
                "cloned_voice_active": cloned_active,
                "cloned_voice": tts_status_meta.get("active_cloned_voice"),
                "language": language_mode,
                "resolved_language": last_resolved_language,
                "bcp47": SUPPORTED_LANGUAGES[last_resolved_language]["bcp47"],
                "supported_languages": [*SUPPORTED_LANGUAGES.keys(), "Auto"],
                "call_direction": call_direction,
                "stream_enabled": stream_enabled,
                "conversation_state": "LISTENING",
            }
        )

        async def _send_initial_greeting(greet_lang: str, voice_id: Optional[str]) -> None:
            nonlocal active_utterance_id
            utt_id = "utt-greeting-0"
            active_utterance_id = utt_id
            greet_started = time.perf_counter()

            def _is_cancelled() -> bool:
                return utt_id in cancelled_utterance_ids

            try:
                if _is_cancelled() or SessionLocal is None:
                    return
                canonical_lang = (
                    greet_lang if greet_lang in SUPPORTED_LANGUAGES else "Telugu"
                )
                greeting_text = build_initial_greeting(
                    language=canonical_lang,
                    call_direction=call_direction,
                    customer_name=customer.name if customer else None,
                    customer=customer,
                )
                bcp47 = SUPPORTED_LANGUAGES[canonical_lang]["bcp47"]
                tts_meta = tts_status_meta
                use_server_sarvam = (
                    active_tts_provider in {"sarvam", "sarvam_voice_cloning"}
                    and bool(tts_meta.get("ready"))
                )
                active_clone = tts_meta.get("active_cloned_voice")
                effective_clone_id = active_clone["voice_id"] if active_clone else None
                effective_clone_name = active_clone["voice_name"] if active_clone else None
                configured_pace = resolve_configured_speech_pace(
                    None, getattr(app_settings, "speech_pace", None)
                )

                def _persist_greeting_bg() -> None:
                    try:
                        with SessionLocal() as p_db:
                            g_cfg = SettingsService(p_db).get_or_create_default()
                            ConversationService(p_db).add_message(
                                conversation.id,
                                ConversationMessageCreate(speaker="ai", content=greeting_text),
                            )
                            if g_cfg.memory_enabled:
                                session_memory.append_turn(
                                    str(conversation.id),
                                    role="ai",
                                    content=greeting_text,
                                    ttl_minutes=g_cfg.redis_session_ttl_mins,
                                    max_turns=g_cfg.memory_window_turns,
                                )
                    except Exception:
                        pass

                asyncio.create_task(asyncio.to_thread(_persist_greeting_bg))

                unified_greet_cfg = get_unified_voice_config(
                    language=canonical_lang,
                    voice_id=voice_id or active_voice_id,
                )
                planned_provider = (
                    "sarvam_voice_cloning"
                    if (use_server_sarvam and effective_clone_id)
                    else ("sarvam" if use_server_sarvam else "browser")
                )
                await safe_send(
                    {
                        "type": "ai_stream_start",
                        "conversation_id": str(conversation.id),
                        "utterance_id": utt_id,
                        "turn_seq": 0,
                        "is_greeting": True,
                        "mode": get_llm_status()["provider"],
                        "model": settings.GEMINI_MODEL or "gemini-2.5-flash",
                        "tts_model": unified_greet_cfg.model,
                        "language": canonical_lang,
                        "requested_language": language_mode,
                        "bcp47": bcp47,
                        "grounded": False,
                        "rag_ms": 0.0,
                        "tts_provider": planned_provider,
                        "cloned_voice_active": bool(effective_clone_id),
                        "voice_id": effective_clone_id or unified_greet_cfg.speaker,
                        "voice_name": effective_clone_name,
                        "speech_pace": configured_pace if effective_clone_id else unified_greet_cfg.pace,
                        "streamed_tts": use_server_sarvam,
                        "sources": [],
                    }
                )
                if _is_cancelled():
                    return

                actual_provider = planned_provider
                actual_voice_id = effective_clone_id or unified_greet_cfg.speaker
                first_chunk_ms: Optional[float] = None
                tts_ms: Optional[float] = None
                chunk_sent = False
                greet_chunks_sent = 0

                if use_server_sarvam and not effective_clone_id and synthesize_sarvam_tts is _ORIG_SYNTH_SARVAM:
                    try:
                        idx = 0
                        async for wav_bytes, pregen_cfg in iter_pregenerated_greeting_wav_chunks(
                            greeting_text,
                            language=canonical_lang,
                            voice_id=unified_greet_cfg.speaker,
                        ):
                            if _is_cancelled():
                                return
                            actual_voice_id = pregen_cfg.speaker
                            actual_provider = "sarvam"
                            if first_chunk_ms is None:
                                first_chunk_ms = round((time.perf_counter() - greet_started) * 1000.0, 1)
                            tts_ms = round((time.perf_counter() - greet_started) * 1000.0, 1)
                            await safe_send(
                                {
                                    "type": "tts_audio_chunk",
                                    "conversation_id": str(conversation.id),
                                    "utterance_id": utt_id,
                                    "turn_seq": 0,
                                    "chunk_index": idx,
                                    "text": greeting_text if idx == 0 else "",
                                    "tts_provider": "sarvam",
                                    "tts_model": pregen_cfg.model,
                                    "media_type": "audio/wav",
                                    "voice_id": pregen_cfg.speaker,
                                    "voice_name": None,
                                    "sample_rate": pregen_cfg.sample_rate,
                                    "tts_ms": tts_ms,
                                    "first_audio_chunk_ms": first_chunk_ms,
                                    "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                                    "language": canonical_lang,
                                    "conversation_state": "ASSISTANT_SPEAKING",
                                    "state": "speaking",
                                }
                            )
                            idx += 1
                            greet_chunks_sent += 1
                            chunk_sent = True
                        logger.info(
                            "PREGENERATED_GREETING_SENT conv_id=%s speaker=%s model=%s chunks=%s first_audio_ms=%s words=%s",
                            conversation.id,
                            actual_voice_id,
                            unified_greet_cfg.model,
                            greet_chunks_sent,
                            first_chunk_ms,
                            len(greeting_text.split()),
                        )
                    except Exception:
                        chunk_sent = False

                if use_server_sarvam and not chunk_sent:
                    use_ws_greet = (
                        not effective_clone_id
                        and synthesize_sarvam_tts is _ORIG_SYNTH_SARVAM
                    )
                    if use_ws_greet:
                        spoken = (
                            normalize_text_for_telephone_speech(
                                greeting_text, language=canonical_lang
                            )
                            or greeting_text
                        )
                        bulbul_pace = round(
                            max(0.7, min(1.4, float(getattr(settings, "TELEPHONY_TTS_PACE", 0.98)))),
                            2,
                        )
                        pcm_buf = bytearray()
                        sr = 22050
                        min_wav_pcm = 22050

                        async def _greet_seg_iter() -> AsyncIterator[str]:
                            logger.info(
                                "VOICE_TTS_SPLIT path=greeting utt=%s chars=%d text=%r",
                                utt_id,
                                len(spoken),
                                spoken,
                            )
                            yield spoken

                        try:
                            ws_t0 = time.perf_counter()
                            async for pcm_bytes, _mt, sp in stream_sarvam_tts_websocket(
                                _greet_seg_iter(),
                                language=canonical_lang,
                                voice_id=voice_id,
                                sample_rate=sr,
                                output_audio_codec="linear16",
                                pace=bulbul_pace,
                                temperature=settings.TELEPHONY_TTS_TEMPERATURE,
                                pitch=settings.TELEPHONY_TTS_PITCH,
                                min_buffer_size=80,
                                max_chunk_length=250,
                            ):
                                if _is_cancelled():
                                    return
                                actual_voice_id = sp
                                actual_provider = "sarvam"
                                if not pcm_bytes:
                                    continue
                                usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
                                if usable <= 0:
                                    continue
                                pcm_buf.extend(pcm_bytes[:usable])
                                if len(pcm_buf) >= min_wav_pcm:
                                    trimmed_g = trim_pcm_silence(
                                        bytes(pcm_buf),
                                        sample_rate=sr,
                                        max_head_ms=35,
                                        max_tail_ms=45,
                                    )
                                    wav_bytes = pcm_to_wav_bytes(trimmed_g or bytes(pcm_buf), sample_rate=sr)
                                    pcm_buf.clear()
                                    tts_ms = round((time.perf_counter() - ws_t0) * 1000.0, 1)
                                    if first_chunk_ms is None:
                                        first_chunk_ms = round(
                                            (time.perf_counter() - greet_started) * 1000.0, 1
                                        )
                                    await safe_send(
                                        {
                                            "type": "tts_audio_chunk",
                                            "conversation_id": str(conversation.id),
                                            "utterance_id": utt_id,
                                            "turn_seq": 0,
                                            "chunk_index": greet_chunks_sent,
                                            "text": greeting_text if greet_chunks_sent == 0 else "",
                                            "tts_provider": "sarvam",
                                            "media_type": "audio/wav",
                                            "voice_id": sp,
                                            "voice_name": None,
                                            "sample_rate": sr,
                                            "tts_ms": tts_ms,
                                            "first_audio_chunk_ms": first_chunk_ms,
                                            "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                                            "language": canonical_lang,
                                            "conversation_state": "ASSISTANT_SPEAKING",
                                            "state": "speaking",
                                        }
                                    )
                                    greet_chunks_sent += 1
                                    chunk_sent = True

                            if pcm_buf and not _is_cancelled():
                                wav_bytes = pcm_to_wav_bytes(bytes(pcm_buf), sample_rate=sr)
                                pcm_buf.clear()
                                tts_ms = round((time.perf_counter() - ws_t0) * 1000.0, 1)
                                if first_chunk_ms is None:
                                    first_chunk_ms = round(
                                        (time.perf_counter() - greet_started) * 1000.0, 1
                                    )
                                await safe_send(
                                    {
                                        "type": "tts_audio_chunk",
                                        "conversation_id": str(conversation.id),
                                        "utterance_id": utt_id,
                                        "turn_seq": 0,
                                        "chunk_index": greet_chunks_sent,
                                        "text": greeting_text if greet_chunks_sent == 0 else "",
                                        "tts_provider": "sarvam",
                                        "media_type": "audio/wav",
                                        "voice_id": actual_voice_id,
                                        "voice_name": None,
                                        "sample_rate": sr,
                                        "tts_ms": tts_ms,
                                        "first_audio_chunk_ms": first_chunk_ms,
                                        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                                        "language": canonical_lang,
                                        "conversation_state": "ASSISTANT_SPEAKING",
                                        "state": "speaking",
                                    }
                                )
                                greet_chunks_sent += 1
                                chunk_sent = True
                        except Exception:
                            if not chunk_sent:
                                use_ws_greet = False

                    if not chunk_sent:
                        try:
                            if effective_clone_id:
                                tts_res = await synthesize_preferred_speech(
                                    greeting_text,
                                    cloned_voice_id=effective_clone_id,
                                    language=canonical_lang,
                                    voice_id=voice_id,
                                    output_audio_codec="mp3",
                                    pace=configured_pace,
                                    fallback_fn=synthesize_sarvam_tts,
                                )
                            else:
                                spoken = (
                                    normalize_text_for_telephone_speech(
                                        greeting_text, language=canonical_lang
                                    )
                                    or greeting_text
                                )
                                tts_res = await synthesize_sarvam_tts(
                                    spoken,
                                    language=canonical_lang,
                                    voice_id=voice_id,
                                    output_audio_codec="mp3",
                                    pace=float(getattr(settings, "TELEPHONY_TTS_PACE", 0.98)),
                                    temperature=settings.TELEPHONY_TTS_TEMPERATURE,
                                    pitch=settings.TELEPHONY_TTS_PITCH,
                                )
                            if _is_cancelled():
                                return
                            actual_provider = tts_res.provider
                            actual_voice_id = tts_res.voice_id
                            tts_ms = float(tts_res.latency_ms or 0.0)
                            first_chunk_ms = round(
                                (time.perf_counter() - greet_started) * 1000.0, 1
                            )
                            await safe_send(
                                {
                                    "type": "tts_audio_chunk",
                                    "conversation_id": str(conversation.id),
                                    "utterance_id": utt_id,
                                    "turn_seq": 0,
                                    "chunk_index": 0,
                                    "text": greeting_text,
                                    "tts_provider": tts_res.provider,
                                    "media_type": tts_res.media_type,
                                    "voice_id": tts_res.voice_id,
                                    "voice_name": (
                                        effective_clone_name
                                        if tts_res.provider == "sarvam_voice_cloning"
                                        else None
                                    ),
                                    "sample_rate": tts_res.sample_rate,
                                    "tts_ms": round(tts_ms, 1),
                                    "first_audio_chunk_ms": first_chunk_ms,
                                    "audio_base64": base64.b64encode(
                                        tts_res.audio_bytes
                                    ).decode("ascii"),
                                    "language": canonical_lang,
                                    "conversation_state": "ASSISTANT_SPEAKING",
                                    "state": "speaking",
                                }
                            )
                            greet_chunks_sent = 1
                            chunk_sent = True
                        except (SarvamTtsError, VoiceOrchestratorError, ValueError) as exc:
                            actual_provider = "browser"
                            await safe_send(
                                {
                                    "type": "tts_fallback",
                                    "utterance_id": utt_id,
                                    "turn_seq": 0,
                                    "reason": getattr(exc, "message", str(exc)),
                                    "fallback_provider": "browser",
                                }
                            )

                if _is_cancelled():
                    return

                await safe_send(
                    {
                        "type": "ai_response",
                        "conversation_id": str(conversation.id),
                        "utterance_id": utt_id,
                        "turn_seq": 0,
                        "is_greeting": True,
                        "call_stage": 1,
                        "stage_label": "STAGE_1_GREETING",
                        "text": greeting_text,
                        "mode": get_llm_status()["provider"],
                        "model": settings.GEMINI_MODEL or "gemini-2.5-flash",
                        "grounded": False,
                        "intent_route": "greeting",
                        "language": canonical_lang,
                        "requested_language": language_mode,
                        "bcp47": bcp47,
                        "sources": [],
                        "tts_provider": actual_provider,
                        "voice_id": actual_voice_id,
                        "voice_name": (
                            effective_clone_name
                            if actual_provider == "sarvam_voice_cloning"
                            else None
                        ),
                        "cloned_voice_active": actual_provider == "sarvam_voice_cloning",
                        "speech_pace": configured_pace,
                        "streamed_tts": chunk_sent,
                        "tts_chunk_count": greet_chunks_sent,
                        "state": "speaking",
                        "conversation_state": "ASSISTANT_SPEAKING",
                    }
                )
                if chunk_sent:
                    await safe_send(
                        {
                            "type": "tts_stream_end",
                            "conversation_id": str(conversation.id),
                            "utterance_id": utt_id,
                            "turn_seq": 0,
                            "chunk_count": greet_chunks_sent,
                            "tts_provider": actual_provider,
                            "voice_id": actual_voice_id,
                            "first_audio_chunk_ms": first_chunk_ms,
                            "tts_ms": tts_ms,
                            "conversation_state": "ASSISTANT_SPEAKING",
                        }
                    )
            except asyncio.CancelledError:
                return
            finally:
                if active_utterance_id == utt_id:
                    active_utterance_id = None

        if greet_enabled and not resumed and not text_only_session:
            call_memory["stage"] = 1
            active_turn_task = asyncio.create_task(
                _send_initial_greeting(last_resolved_language, active_voice_id)
            )

        if not text_only_session and os.getenv("PYTEST_CURRENT_TEST") is None:
            async def _warm_call_pipelines() -> None:
                await asyncio.sleep(0.08)
                try:
                    warm_stt_client()
                except Exception:
                    pass

                await asyncio.gather(
                    warm_qdrant_vector_cache(),
                    warm_gemini_llm_and_embeddings(),
                    return_exceptions=True,
                )

            asyncio.create_task(_warm_call_pipelines())

        async def _spawn_voice_or_text_turn(
            *,
            utt_id: str,
            seq: int,
            raw_audio: Optional[bytes] = None,
            debug_raw_audio: Optional[bytes] = None,
            audio_mime: str = "audio/webm",
            audio_sample_rate: int = 16000,
            pre_transcribed: Optional[Dict[str, Any]] = None,
            user_text: Optional[str] = None,
            requested_lang: str,
            fallback_lang: str,
            use_stream: bool,
            voice_id: Optional[str],
            speech_silence_ms: Optional[float] = None,
            spec_events_snap: Optional[List[Dict[str, Any]]] = None,
            speculative_hit: bool = False,
        ) -> None:
            nonlocal last_resolved_language, active_utterance_id
            turn_started_at = time.perf_counter()

            def _is_cancelled() -> bool:
                return utt_id in cancelled_utterance_ids

            try:
                detected_code: Optional[str] = None
                stt_ms: Optional[float] = None
                resolved_lang = (
                    requested_lang
                    if requested_lang in SUPPORTED_LANGUAGES
                    else fallback_lang
                )

                if pre_transcribed is not None:
                    stt_result = pre_transcribed
                    user_text = stt_result["text"]
                    resolved_lang = stt_result["language"]
                    detected_code = stt_result["detected_language"]
                    stt_ms = stt_result.get("stt_ms")
                    last_resolved_language = resolved_lang
                    logger.info(
                        "LIVE_STT_TURN_AUDIT conv_id=%s turn=%s path=%s request_config=%s raw_transcript=%r processed_text=%r",
                        conversation.id,
                        seq,
                        stt_result.get("path", "ws_stream"),
                        json.dumps(stt_result.get("request_config") or {}, ensure_ascii=False),
                        stt_result.get("raw_transcript"),
                        user_text,
                    )

                    await safe_send(
                        {
                            "type": "transcription",
                            "conversation_id": str(conversation.id),
                            "utterance_id": utt_id,
                            "turn_seq": seq,
                            "text": user_text,
                            "raw_transcript": stt_result.get("raw_transcript"),
                            "ambiguous_entity": stt_result.get("ambiguous_entity"),
                            "language": resolved_lang,
                            "requested_language": requested_lang,
                            "detected_language": detected_code,
                            "language_probability": stt_result["language_probability"],
                            "duration_seconds": stt_result["duration_seconds"],
                            "processing_seconds": stt_result["processing_seconds"],
                            "stt_ms": stt_ms,
                            "conversation_state": "PROCESSING",
                        }
                    )
                elif raw_audio is not None:
                    await safe_send(
                        {
                            "type": "status",
                            "state": "transcribing",
                            "conversation_state": "PROCESSING",
                            "subphase": "transcribing",
                            "utterance_id": utt_id,
                            "turn_seq": seq,
                        }
                    )
                    try:
                        with SessionLocal() as stt_db:
                            if audio_mime.startswith("audio/pcm"):
                                stt_t0 = time.perf_counter()
                                pcm_text = await transcribe_sarvam_pcm(
                                    raw_audio,
                                    sample_rate=audio_sample_rate,
                                    language=requested_lang,
                                    db=stt_db,
                                    denoise=False,
                                )
                                clean_pcm_text = (pcm_text or "").strip()
                                if not clean_pcm_text:
                                    raise SarvamSttError("EMPTY_SPEECH", "No speech was detected. Please try again.")
                                stt_elapsed = round((time.perf_counter() - stt_t0) * 1000.0, 2)
                                r_lang, r_code = _normalize_sarvam_lang(None, fallback_lang, clean_pcm_text)
                                stt_result = {
                                    "text": clean_pcm_text,
                                    "raw_transcript": clean_pcm_text,
                                    "path": "rest_pcm",
                                    "request_config": {
                                        "model": settings.SARVAM_STT_MODEL,
                                        "mode": settings.SARVAM_STT_MODE,
                                        "language": requested_lang,
                                        "sample_rate": audio_sample_rate,
                                        "input_audio_codec": "wav",
                                    },
                                    "ambiguous_entity": detect_ambiguous_customer_name(
                                        clean_pcm_text,
                                        stt_db,
                                        allow_name_ambiguity=(call_direction != "outbound"),
                                    ),
                                    "language": r_lang,
                                    "detected_language": r_code,
                                    "language_probability": 1.0,
                                    "duration_seconds": round(len(raw_audio) / max(1, audio_sample_rate * 2), 2),
                                    "processing_seconds": round(stt_elapsed / 1000.0, 3),
                                    "stt_ms": stt_elapsed,
                                }
                            else:
                                stt_result = await transcribe_sarvam_audio(
                                    raw_audio,
                                    language=requested_lang,
                                    fallback_language=fallback_lang,
                                    db=stt_db,
                                    allow_name_ambiguity=(call_direction != "outbound"),
                                )
                    except SarvamSttError as exc:
                        if _is_cancelled():
                            return
                        recoverable = exc.code in {
                            "EMPTY_SPEECH",
                            "AUDIO_TOO_SHORT",
                            "EMPTY_AUDIO",
                        }
                        await safe_send(
                            {
                                "type": "error",
                                "code": exc.code,
                                "message": (
                                    TENGLISH_UNCLEAR_SPEECH_PROMPT
                                    if recoverable and (requested_lang == "Auto" or fallback_lang == "Telugu")
                                    else exc.message
                                ),
                                "state": "listening" if recoverable else "error",
                                "conversation_state": (
                                    "LISTENING" if recoverable else "ERROR"
                                ),
                                "recoverable": recoverable,
                                "utterance_id": utt_id,
                                "turn_seq": seq,
                            }
                        )
                        return

                    if _is_cancelled():
                        return

                    user_text = stt_result["text"]
                    resolved_lang = stt_result["language"]
                    detected_code = stt_result["detected_language"]
                    stt_ms = stt_result.get("stt_ms")
                    last_resolved_language = resolved_lang
                    logger.info(
                        "LIVE_STT_TURN_AUDIT conv_id=%s turn=%s path=%s request_config=%s raw_transcript=%r processed_text=%r",
                        conversation.id,
                        seq,
                        stt_result.get("path", "rest"),
                        json.dumps(stt_result.get("request_config") or {}, ensure_ascii=False),
                        stt_result.get("raw_transcript"),
                        user_text,
                    )

                    await safe_send(
                        {
                            "type": "transcription",
                            "conversation_id": str(conversation.id),
                            "utterance_id": utt_id,
                            "turn_seq": seq,
                            "text": user_text,
                            "raw_transcript": stt_result.get("raw_transcript"),
                            "ambiguous_entity": stt_result.get("ambiguous_entity"),
                            "language": resolved_lang,
                            "requested_language": requested_lang,
                            "detected_language": detected_code,
                            "language_probability": stt_result["language_probability"],
                            "duration_seconds": stt_result["duration_seconds"],
                            "processing_seconds": stt_result["processing_seconds"],
                            "stt_ms": stt_ms,
                            "conversation_state": "PROCESSING",
                        }
                    )

                assert user_text is not None
                if _is_cancelled():
                    return

                stt_dur_s = (
                    stt_result.get("duration_seconds")
                    if (pre_transcribed is not None or raw_audio is not None)
                    else None
                )
                last_q_now = ((call_memory.get("call_state") or {}).get("last_question_asked")) if call_memory else None
                low_conf, low_conf_reason = detect_stt_hallucination(
                    user_text,
                    last_question_asked=last_q_now,
                    duration_seconds=stt_dur_s,
                )
                if low_conf:
                    logger.warning(
                        "STT_HALLUCINATION_BLOCKED conv_id=%s turn=%s reason=%s raw_transcript=%r",
                        conversation.id,
                        seq,
                        low_conf_reason,
                        stt_result.get("raw_transcript", user_text),
                    )
                    resolved_lang = fallback_lang or last_resolved_language
                    last_resolved_language = resolved_lang
                if call_memory is not None:
                    call_memory["last_stt_low_confidence"] = bool(low_conf)
                    call_memory["last_stt_low_confidence_reason"] = low_conf_reason
                    call_memory["last_stt_duration_seconds"] = stt_dur_s
                audio_to_save = debug_raw_audio if debug_raw_audio is not None else raw_audio
                if audio_to_save:
                    save_debug_stt_turn(
                        conversation.id,
                        seq,
                        audio_to_save,
                        audio_mime=audio_mime,
                        sample_rate=audio_sample_rate,
                        transcript=user_text,
                        stt_config=(
                            stt_result.get("request_config")
                            or {
                                "model": settings.SARVAM_STT_MODEL,
                                "mode": settings.SARVAM_STT_MODE,
                                "language": requested_lang,
                            }
                        ),
                        low_confidence=low_conf,
                        low_confidence_reason=low_conf_reason,
                    )

                nonlocal language_mode
                if not low_conf:
                    explicit_switch = detect_language_switch(user_text)
                    if explicit_switch in SUPPORTED_LANGUAGES:
                        language_mode = explicit_switch
                        resolved_lang = explicit_switch
                        last_resolved_language = explicit_switch
                        if call_memory is not None and isinstance(call_memory.get("call_state"), dict):
                            call_memory["call_state"]["call_language"] = explicit_switch
                        try:
                            with SessionLocal() as lang_db:
                                ConversationService(lang_db).update_conversation(
                                    conversation.id,
                                    ConversationUpdate(language=explicit_switch),
                                )
                        except Exception:
                            pass
                    else:
                        turn_lang_info = analyze_multilingual_turn(
                            user_text,
                            requested_language=requested_lang,
                            detected_code=detected_code,
                            fallback_language=fallback_lang,
                        )
                        resolved_lang = turn_lang_info["response_language"]
                        anchored_ws = (
                            ((call_memory or {}).get("call_state") or {}).get("call_language")
                            or last_resolved_language
                            or fallback_lang
                        )
                        if (
                            anchored_ws == "Telugu"
                            and resolved_lang == "English"
                            and not str(turn_lang_info.get("code_mix_style") or "").startswith("switched_")
                        ):
                            _u_low = (user_text or "").lower()
                            _has_te = bool(re.search(r"[\u0C00-\u0C7F]", user_text or ""))
                            _kb_kw = any(
                                k in _u_low
                                for k in (
                                    "thank", "pro", "advance", "international", "plan", "plans", "fans",
                                    "difference", "diff", "demo", "arrange", "price", "cost", "feature",
                                    "commission", "delivery", "shiprocket", "website", "billing", "pos",
                                    "okay", "ok", "yes", "sure", "tomorrow", "today", "business",
                                )
                            )
                            if _has_te or _kb_kw or len((user_text or "").split()) <= 5:
                                resolved_lang = "Telugu"

                if use_stream:
                    updated_lang = await _execute_streaming_query(
                        safe_send=safe_send,
                        is_cancelled=_is_cancelled,
                        conversation_id=conversation.id,
                        customer_scope_id=customer_scope_id,
                        customer_name=customer.name if customer else None,
                        customer_record=customer,
                        user_text=user_text,
                        requested_language=requested_lang,
                        resolved_language=resolved_lang,
                        fallback_language=fallback_lang,
                        detected_code=detected_code,
                        active_tts_provider=active_tts_provider,
                        active_voice_id=voice_id,
                        utterance_id=utt_id,
                        turn_seq=seq,
                        stt_ms=stt_ms,
                        turn_started_at=turn_started_at,
                        speech_silence_ms=speech_silence_ms,
                        spec_events=spec_events_snap,
                        speculative_hit=speculative_hit,
                        call_memory=call_memory,
                        turn_playback_registry=turn_playback_registry,
                    )
                else:
                    updated_lang = await _execute_non_streaming_query(
                        safe_send=safe_send,
                        conversation_id=conversation.id,
                        customer_scope_id=customer_scope_id,
                        user_text=user_text,
                        requested_language=requested_lang,
                        resolved_language=resolved_lang,
                        detected_code=detected_code,
                        active_tts_provider=active_tts_provider,
                        utterance_id=utt_id,
                        turn_seq=seq,
                        stt_ms=stt_ms,
                        turn_started_at=turn_started_at,
                        call_memory=call_memory,
                        turn_playback_registry=turn_playback_registry,
                    )

                if updated_lang in SUPPORTED_LANGUAGES:
                    last_resolved_language = updated_lang
            except asyncio.CancelledError:
                return
            finally:
                if active_utterance_id == utt_id:
                    active_utterance_id = None

        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                chunk = message["bytes"]
                if not chunk:
                    await safe_send(
                        {
                            "type": "error",
                            "code": "EMPTY_AUDIO",
                            "message": "Received an empty audio frame.",
                            "state": "listening",
                            "conversation_state": "LISTENING",
                            "recoverable": True,
                        }
                    )
                    continue

                if (
                    active_audio_utterance_id
                    and active_audio_utterance_id in cancelled_utterance_ids
                ):
                    audio_buffer.clear()
                    continue

                bytes_received += len(chunk)
                if len(audio_buffer) + len(chunk) > settings.SARVAM_MAX_AUDIO_BYTES:
                    audio_buffer.clear()
                    audio_overflow = True
                    await safe_send(
                        {
                            "type": "error",
                            "code": "AUDIO_TOO_LARGE",
                            "message": (
                                f"Audio recording exceeds maximum size of "
                                f"{settings.SARVAM_MAX_AUDIO_BYTES // (1024 * 1024)} MB."
                            ),
                            "state": "listening",
                            "conversation_state": "LISTENING",
                            "recoverable": True,
                        }
                    )
                    continue

                if not audio_overflow:
                    if (active_utterance_id or active_playback_utt_id):
                        if active_audio_utterance_id is not None:
                            last_pb_voice_rx_at = time.perf_counter()
                        elif len(chunk) >= 2:
                            try:
                                import array as _arr_pb
                                _s_arr = _arr_pb.array("h")
                                _usable_pb = len(chunk) - (len(chunk) % 2)
                                _s_arr.frombytes(chunk[:min(_usable_pb, 4096)])
                                if _s_arr and max(abs(min(_s_arr)), abs(max(_s_arr))) >= 220:
                                    last_pb_voice_rx_at = time.perf_counter()
                            except Exception:
                                last_pb_voice_rx_at = time.perf_counter()
                    if continuous_stt_mode and active_audio_utterance_id is None and (active_utterance_id or active_playback_utt_id):
                        # Passive continuous stream during AI playback: keep ~1.2s rolling PCM onset buffer + feed STT
                        continuous_pcm_ring.extend(chunk)
                        if len(continuous_pcm_ring) > 38400:
                            del continuous_pcm_ring[: len(continuous_pcm_ring) - 38400]
                    else:
                        audio_buffer.extend(chunk)
                    logger.info(
                        "BARGE_DEBUG mic_chunk_rx ts_ms=%d bytes=%d live_stt_open=%s playback_active=%s active_utt=%s",
                        int(time.time() * 1000),
                        len(chunk),
                        bool(live_stt_sess is not None and live_stt_sess.is_alive and not live_stt_failed),
                        bool(active_utterance_id or active_playback_utt_id),
                        active_utterance_id or active_playback_utt_id,
                    )
                    if active_audio_mime.startswith("audio/pcm"):
                        if live_stt_sess is None or not live_stt_sess.is_alive or live_stt_failed:
                            await _ensure_live_stt_session(active_audio_sample_rate)
                        if live_stt_sess is not None and not live_stt_failed:
                            try:
                                await live_stt_sess.send_audio(
                                    chunk,
                                    encoding="audio/wav",
                                    sample_rate=active_audio_sample_rate,
                                )
                            except Exception:
                                live_stt_failed = True
                        elif live_stt_connect_task is not None and len(live_stt_backlog) < 128:
                            live_stt_backlog.append(chunk)

                await safe_send(
                    {
                        "type": "audio_ack",
                        "utterance_id": active_audio_utterance_id,
                        "bytes_received": bytes_received,
                        "buffered_bytes": len(audio_buffer),
                    }
                )
                continue

            raw_text = message.get("text")
            if not raw_text:
                continue

            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError:
                payload = {"type": "user_message", "text": raw_text}

            msg_type = payload.get("type")

            if msg_type == "ping":
                await safe_send({"type": "pong"})
                continue

            if msg_type == "set_language":
                try:
                    new_lang = validate_language(
                        payload.get("language"), allow_auto=True
                    )
                    language_mode = new_lang
                    if new_lang in SUPPORTED_LANGUAGES:
                        last_resolved_language = new_lang
                        conv_service.update_conversation(
                            conversation.id, ConversationUpdate(language=new_lang)
                        )
                    bcp_target = (
                        SUPPORTED_LANGUAGES[last_resolved_language]["bcp47"]
                        if last_resolved_language in SUPPORTED_LANGUAGES
                        else "en-IN"
                    )
                    await safe_send(
                        {
                            "type": "language_updated",
                            "language": new_lang,
                            "resolved_language": last_resolved_language,
                            "bcp47": bcp_target,
                        }
                    )
                except VoiceOrchestratorError as exc:
                    await safe_send(
                        {"type": "error", "code": exc.code, "message": exc.message}
                    )
                continue

            if msg_type == "set_voice":
                active_voice_id = (payload.get("voice_id") or "").strip() or None
                await safe_send(
                    {
                        "type": "voice_updated",
                        "voice_id": active_voice_id,
                    }
                )
                continue

            if msg_type == "set_tts_provider":
                next_provider = (payload.get("provider") or "").strip().lower()
                if next_provider not in {"sarvam", "browser"}:
                    await safe_send(
                        {
                            "type": "error",
                            "code": "INVALID_TTS_PROVIDER",
                            "message": "TTS provider must be 'sarvam' or 'browser'.",
                        }
                    )
                    continue
                if next_provider == "browser":
                    live_clone = resolve_active_cloned_voice(db)
                    if live_clone and get_sarvam_tts_status()["ready"]:
                        active_tts_provider = "sarvam"
                        await safe_send(
                            {
                                "type": "tts_provider_updated",
                                "provider": "sarvam",
                                "fallback": False,
                                "cloned_voice_locked": True,
                                "message": "Personal cloned voice is active; keeping Sarvam cloned voice output.",
                            }
                        )
                        continue
                if next_provider == "sarvam" and not get_sarvam_tts_status()["ready"]:
                    active_tts_provider = "browser"
                    await safe_send(
                        {
                            "type": "tts_provider_updated",
                            "provider": "browser",
                            "fallback": True,
                            "message": "Sarvam TTS key not configured; using browser SpeechSynthesis.",
                        }
                    )
                    continue
                active_tts_provider = next_provider
                await safe_send(
                    {
                        "type": "tts_provider_updated",
                        "provider": active_tts_provider,
                        "fallback": False,
                    }
                )
                continue

            if msg_type == "audio_stream_start":
                continuous_stt_mode = True
                active_audio_mime = (payload.get("mime_type") or "audio/pcm").strip().lower()
                active_audio_sample_rate = max(8000, min(48000, int(payload.get("sample_rate") or 16000)))
                await _ensure_live_stt_session(active_audio_sample_rate)
                await safe_send({"type": "audio_stream_ready", "sample_rate": active_audio_sample_rate})
                continue

            if msg_type == "vad_speech_active":
                dur_ms = float(payload.get("duration_ms") or 0)
                is_pb = bool(active_utterance_id or active_playback_utt_id)
                logger.info(
                    "BARGE_DEBUG client_vad ts_ms=%d duration_ms=%.1f playback_active=%s",
                    int(time.time() * 1000),
                    dur_ms,
                    is_pb,
                )
                if is_pb and dur_ms >= 400.0:
                    await _trigger_barge_in(
                        reason="vad_400ms",
                        played_text=payload.get("played_text"),
                        played_ms=payload.get("played_ms"),
                    )
                continue

            if msg_type == "interrupt":
                req_reason = str(payload.get("reason") or "client_interrupt")
                target_id = (
                    payload.get("utterance_id")
                    or active_utterance_id
                    or active_playback_utt_id
                    or active_audio_utterance_id
                )
                if active_utterance_id:
                    _track_cancelled(active_utterance_id)
                if active_playback_utt_id:
                    _track_cancelled(active_playback_utt_id)
                if target_id:
                    _track_cancelled(target_id)
                if req_reason != "barge_in":
                    if active_audio_utterance_id:
                        _track_cancelled(active_audio_utterance_id)
                    active_audio_utterance_id = None
                    audio_buffer.clear()
                    audio_overflow = False
                    if not continuous_stt_mode:
                        await _close_live_stt()
                elif continuous_pcm_ring and not audio_buffer:
                    audio_buffer.extend(continuous_pcm_ring)
                    continuous_pcm_ring.clear()
                cancelled_prev = await cancel_active_turn(
                    reason=req_reason,
                    played_text_override=payload.get("played_text"),
                )
                await safe_send(
                    {
                        "type": "interrupted",
                        "state": "listening",
                        "conversation_state": "INTERRUPTED",
                        "utterance_id": target_id or cancelled_prev,
                    }
                )
                continue

            if msg_type == "audio_start":
                if payload.get("language"):
                    try:
                        language_mode = validate_language(
                            payload.get("language"), allow_auto=True
                        )
                        if language_mode in SUPPORTED_LANGUAGES:
                            last_resolved_language = language_mode
                    except VoiceOrchestratorError as exc:
                        await safe_send(
                            {"type": "error", "code": exc.code, "message": exc.message}
                        )
                        continue
                if payload.get("voice_id") is not None:
                    cand_voice = (payload.get("voice_id") or "").strip() or None
                    if cand_voice and not active_voice_id:
                        active_voice_id = cand_voice

                barge_req = bool(payload.get("barge_in"))
                if barge_req:
                    await _trigger_barge_in(
                        reason="vad_400ms",
                        played_text=payload.get("played_text"),
                    )
                elif not continuous_stt_mode:
                    if not (active_utterance_id or active_playback_utt_id):
                        await cancel_active_turn(reason="new_audio_start")
                    await _close_live_stt()
                if continuous_pcm_ring:
                    audio_buffer.clear()
                    audio_buffer.extend(continuous_pcm_ring)
                    continuous_pcm_ring.clear()
                elif not payload.get("preserve_buffer"):
                    audio_buffer.clear()
                audio_overflow = False
                active_audio_mime = (payload.get("mime_type") or "audio/webm").strip().lower()
                active_audio_sample_rate = max(8000, min(48000, int(payload.get("sample_rate") or 16000)))
                req_utt_id = (payload.get("utterance_id") or "").strip() or f"utt-{turn_seq + 1}"
                active_audio_utterance_id = req_utt_id
                if active_utterance_id or active_playback_utt_id:
                    last_pb_voice_rx_at = time.perf_counter()
                current_utterance_partials.clear()
                current_utterance_spec_count = 0

                if active_audio_mime.startswith("audio/pcm"):
                    await _ensure_live_stt_session(active_audio_sample_rate)
                await safe_send(
                    {
                        "type": "status",
                        "state": "listening",
                        "conversation_state": (
                            "USER_SPEAKING"
                            if payload.get("speech_detected")
                            else "LISTENING"
                        ),
                        "utterance_id": req_utt_id,
                    }
                )
                continue

            if msg_type == "audio_end":
                req_language = payload.get("language") or language_mode
                try:
                    req_language = validate_language(req_language, allow_auto=True)
                    language_mode = req_language
                    if req_language in SUPPORTED_LANGUAGES:
                        last_resolved_language = req_language
                except VoiceOrchestratorError as exc:
                    audio_buffer.clear()
                    audio_overflow = False
                    await safe_send(
                        {"type": "error", "code": exc.code, "message": exc.message}
                    )
                    continue

                if audio_overflow:
                    audio_overflow = False
                    audio_buffer.clear()
                    continue

                raw_audio = bytes(audio_buffer)
                end_mime = active_audio_mime
                end_sr = active_audio_sample_rate
                audio_buffer.clear()
                req_utt_id = (
                    (payload.get("utterance_id") or "").strip()
                    or active_audio_utterance_id
                    or f"utt-{turn_seq + 1}"
                )
                active_audio_utterance_id = None
                last_audio_end_at = time.perf_counter()
                captured_partials = list(current_utterance_partials)
                current_utterance_partials.clear()

                if not _track_processed(req_utt_id):
                    await _close_live_stt()
                    continue

                if not raw_audio:
                    await _close_live_stt()
                    await safe_send(
                        {
                            "type": "error",
                            "code": "EMPTY_AUDIO",
                            "message": "No audio was captured. Please try speaking again.",
                            "state": "listening",
                            "conversation_state": "LISTENING",
                            "recoverable": True,
                            "utterance_id": req_utt_id,
                        }
                    )
                    continue

                pre_transcribed: Optional[Dict[str, Any]] = None
                if live_stt_connect_task is not None or live_stt_sess is not None:
                    stt_end_t0 = time.perf_counter()
                    try:
                        if live_stt_connect_task is not None and not live_stt_connect_task.done():
                            await asyncio.wait_for(live_stt_connect_task, timeout=0.6)
                        if live_stt_sess is not None and not live_stt_failed:
                            while live_stt_backlog:
                                pending = live_stt_backlog.pop(0)
                                await live_stt_sess.send_audio(
                                    pending,
                                    encoding="audio/wav",
                                    sample_rate=end_sr,
                                )
                            flush_to = 0.35 if captured_partials else 0.85
                            ws_text, ws_code = await live_stt_sess.flush_and_collect(timeout_seconds=flush_to)
                            ws_raw_list = list(getattr(live_stt_sess, "_raw_transcripts", []) or [])
                            raw_ws_joined = " | ".join(ws_raw_list) if ws_raw_list else (ws_text or "")
                            ws_req_cfg = dict(getattr(live_stt_sess, "request_config", {}) or {})
                            clean_ws_text = _merge_stt_fragments([*captured_partials, ws_text or ""])
                            if clean_ws_text:
                                stt_elapsed = round((time.perf_counter() - stt_end_t0) * 1000.0, 2)
                                r_lang, r_code = _normalize_sarvam_lang(ws_code, last_resolved_language, clean_ws_text)
                                pre_transcribed = {
                                    "text": clean_ws_text,
                                    "raw_transcript": raw_ws_joined or clean_ws_text,
                                    "path": "ws_stream",
                                    "request_config": ws_req_cfg,
                                    "ambiguous_entity": detect_ambiguous_customer_name(
                                        clean_ws_text,
                                        db,
                                        allow_name_ambiguity=(call_direction != "outbound"),
                                    ),
                                    "language": r_lang,
                                    "detected_language": r_code,
                                    "language_probability": 1.0,
                                    "duration_seconds": round(len(raw_audio) / max(1, end_sr * 2), 2),
                                    "processing_seconds": round(stt_elapsed / 1000.0, 3),
                                    "stt_ms": stt_elapsed,
                                }
                    except Exception:
                        if captured_partials:
                            clean_ws_text = _merge_stt_fragments(captured_partials)
                            if clean_ws_text:
                                stt_elapsed = round((time.perf_counter() - stt_end_t0) * 1000.0, 2)
                                r_lang, r_code = _normalize_sarvam_lang(None, last_resolved_language, clean_ws_text)
                                pre_transcribed = {
                                    "text": clean_ws_text,
                                    "raw_transcript": " | ".join(captured_partials),
                                    "path": "ws_stream_partials",
                                    "request_config": dict(getattr(live_stt_sess, "request_config", {}) or {}),
                                    "ambiguous_entity": detect_ambiguous_customer_name(
                                        clean_ws_text,
                                        db,
                                        allow_name_ambiguity=(call_direction != "outbound"),
                                    ),
                                    "language": r_lang,
                                    "detected_language": r_code,
                                    "language_probability": 1.0,
                                    "duration_seconds": round(len(raw_audio) / max(1, end_sr * 2), 2),
                                    "processing_seconds": round(stt_elapsed / 1000.0, 3),
                                    "stt_ms": stt_elapsed,
                                }
                        else:
                            pre_transcribed = None
                    finally:
                        if continuous_stt_mode and live_stt_sess is not None and live_stt_sess.is_alive and not live_stt_failed:
                            live_stt_sess.reset_utterance()
                        else:
                            await _close_live_stt()
                if pre_transcribed is not None and pre_transcribed.get("text"):
                    last_submitted_user_text = str(pre_transcribed.get("text"))
                elif captured_partials:
                    last_submitted_user_text = _merge_stt_fragments(captured_partials)

                # If AI is currently speaking and this brief utterance was ONLY a short ack ("హా / ok"), do NOT stop AI!
                raw_dur_ms = (len(raw_audio) / max(1, end_sr * 2)) * 1000.0
                if (
                    (active_utterance_id or active_playback_utt_id)
                    and pre_transcribed is not None
                    and raw_dur_ms < 500.0
                    and _is_short_backchannel_ack(pre_transcribed.get("text") or "")
                ):
                    logger.info(
                        "BARGE_DEBUG ignore_short_ack_audio_end ts_ms=%d text=%r dur_ms=%.1f",
                        int(time.time() * 1000),
                        pre_transcribed.get("text"),
                        raw_dur_ms,
                    )
                    continue

                await cancel_active_turn(
                    reason="superseded_by_audio_end",
                    played_text_override=payload.get("played_text"),
                )
                barge_in_active_for_utt = None
                turn_seq += 1
                active_utterance_id = req_utt_id
                active_playback_utt_id = req_utt_id
                use_stream = bool(
                    payload.get("stream")
                    if payload.get("stream") is not None
                    else stream_enabled
                )
                req_voice = (payload.get("voice_id") or active_voice_id or "").strip() or None
                silence_hang_ms = payload.get("silence_hangover_ms")
                matched_spec_events: Optional[List[Dict[str, Any]]] = None
                spec_hit = False
                if spec_pregen_text and pre_transcribed is not None:
                    final_norm = " ".join((pre_transcribed.get("text") or "").strip().split()).lower()
                    spec_norm = spec_pregen_text.lower()
                    spec_last_q = ((call_memory.get("call_state") or {}).get("last_question_asked")) if call_memory else None
                    final_halluc, _ = detect_stt_hallucination(
                        pre_transcribed.get("text") or "",
                        last_question_asked=spec_last_q,
                        duration_seconds=pre_transcribed.get("duration_seconds"),
                    )
                    if (
                        not final_halluc
                        and final_norm
                        and (final_norm == spec_norm or (final_norm.startswith(spec_norm) and len(final_norm.split()) <= len(spec_norm.split()) + 1))
                    ):
                        if spec_pregen_task is not None and not spec_pregen_task.done():
                            try:
                                await asyncio.wait_for(asyncio.shield(spec_pregen_task), timeout=0.45)
                            except Exception:
                                pass
                        if spec_pregen_events and spec_pregen_events[-1].get("event") == "complete":
                            matched_spec_events = list(spec_pregen_events)
                            spec_hit = True
                            if spec_pregen_memory:
                                call_memory.update(spec_pregen_memory)
                _cancel_speculative_pregen()
                active_turn_task = asyncio.create_task(
                    _spawn_voice_or_text_turn(
                        utt_id=req_utt_id,
                        seq=turn_seq,
                        raw_audio=None if pre_transcribed is not None else raw_audio,
                        debug_raw_audio=raw_audio,
                        audio_mime=end_mime,
                        audio_sample_rate=end_sr,
                        pre_transcribed=pre_transcribed,
                        user_text=None,
                        requested_lang=req_language,
                        fallback_lang=last_resolved_language,
                        use_stream=use_stream,
                        voice_id=req_voice,
                        speech_silence_ms=float(silence_hang_ms) if silence_hang_ms is not None else None,
                        spec_events_snap=matched_spec_events,
                        speculative_hit=spec_hit,
                    )
                )
                continue

            if msg_type == "user_message":
                user_text = (payload.get("text") or "").strip()
                if not user_text:
                    await safe_send(
                        {
                            "type": "error",
                            "code": "EMPTY_AUDIO",
                            "message": "No speech was recognized. Please try speaking again.",
                            "state": "listening",
                            "conversation_state": "LISTENING",
                            "recoverable": True,
                        }
                    )
                    continue

                req_language = payload.get("language") or language_mode
                try:
                    req_language = validate_language(req_language, allow_auto=True)
                    language_mode = req_language
                    if req_language in SUPPORTED_LANGUAGES:
                        last_resolved_language = req_language
                except VoiceOrchestratorError as exc:
                    await safe_send(
                        {"type": "error", "code": exc.code, "message": exc.message}
                    )
                    continue

                req_utt_id = (payload.get("utterance_id") or "").strip() or f"utt-{turn_seq + 1}"
                if not _track_processed(req_utt_id):
                    continue

                await cancel_active_turn(reason="superseded_by_user_message")
                turn_seq += 1
                active_utterance_id = req_utt_id
                use_stream = bool(
                    payload.get("stream")
                    if payload.get("stream") is not None
                    else stream_enabled
                )
                req_voice = (payload.get("voice_id") or active_voice_id or "").strip() or None
                active_turn_task = asyncio.create_task(
                    _spawn_voice_or_text_turn(
                        utt_id=req_utt_id,
                        seq=turn_seq,
                        raw_audio=None,
                        user_text=user_text,
                        requested_lang=req_language,
                        fallback_lang=last_resolved_language,
                        use_stream=use_stream,
                        voice_id=req_voice,
                    )
                )
                continue

            if msg_type == "playback_started":
                active_playback_utt_id = payload.get("utterance_id") or active_utterance_id or active_playback_utt_id
                barge_in_active_for_utt = None
                logger.info(
                    "PLAYBACK_START_METRIC conv_id=%s utt_id=%s playback_start_ms=%s stt_ms=%s llm_first_token_ms=%s first_tts_byte_ms=%s speaker=%s",
                    conversation.id,
                    payload.get("utterance_id"),
                    payload.get("playback_start_ms"),
                    payload.get("client_stt_ms"),
                    payload.get("client_llm_first_token_ms"),
                    payload.get("client_first_tts_byte_ms"),
                    mask_voice_id(active_voice_id),
                )
                continue

            if msg_type == "playback_ended":
                ended_utt = payload.get("utterance_id")
                played_override = (payload.get("played_text") or "").strip()
                if ended_utt and played_override:
                    rec = turn_playback_registry.get(ended_utt)
                    if rec is not None and rec.get("interrupted") and rec.get("ai_msg_id") is not None:
                        await asyncio.to_thread(
                            _update_interrupted_history_sync,
                            conversation_id=conversation.id,
                            ai_msg_id=rec.get("ai_msg_id"),
                            played_text=played_override,
                        )
                if not ended_utt or ended_utt == active_playback_utt_id:
                    active_playback_utt_id = None
                continue

            if msg_type == "customer_long_turn_pause":
                elapsed_ms = float(payload.get("speech_elapsed_ms") or 0.0)
                bc_utt = (payload.get("utterance_id") or active_audio_utterance_id or "").strip()
                if (
                    settings.ENABLE_VOICE_BACKCHANNELS
                    and not (active_utterance_id or active_playback_utt_id)
                    and active_tts_provider != "browser"
                    and elapsed_ms >= float(settings.VOICE_BACKCHANNEL_MIN_SPEECH_MS)
                    and bc_utt
                    and backchannel_sent_for_utt != bc_utt
                    and not resolve_active_cloned_voice(db)
                ):
                    bc_lang = (
                        language_mode
                        if language_mode in SUPPORTED_LANGUAGES
                        else last_resolved_language
                    )
                    bc_chunks, bc_text, bc_cfg = get_cached_backchannel_wav_chunks(
                        language=bc_lang,
                        voice_id=active_voice_id or _speaker_for_turn(bc_lang),
                        used_backchannels=call_memory.get("used_backchannels"),
                    )
                    if bc_chunks:
                        backchannel_sent_for_utt = bc_utt
                        call_memory.setdefault("used_backchannels", []).append(bc_text)
                        await safe_send(
                            {
                                "type": "backchannel",
                                "utterance_id": bc_utt,
                                "text": bc_text,
                                "audio_base64": base64.b64encode(b"".join(bc_chunks[:1])).decode("ascii"),
                                "media_type": "audio/wav",
                                "sample_rate": bc_cfg.sample_rate,
                                "voice_id": bc_cfg.speaker,
                                "soft_volume": 0.25,
                            }
                        )
                continue

            if msg_type == "silence_probe":
                async def _run_silence_probe_bg(p_lang: str, p_hon: str, p_text: str, p_utt: str, p_seq: int) -> None:
                    probe_cfg = get_unified_voice_config(language=p_lang, voice_id=active_voice_id)
                    probe_streamed = False
                    if active_tts_provider != "browser" and get_sarvam_tts_status()["ready"]:
                        try:
                            await safe_send(
                                {
                                    "type": "ai_stream_start",
                                    "conversation_id": str(conversation.id),
                                    "utterance_id": p_utt,
                                    "turn_seq": p_seq,
                                    "language": p_lang,
                                    "tts_provider": "sarvam",
                                    "tts_model": probe_cfg.model,
                                    "voice_id": probe_cfg.speaker,
                                    "speech_pace": probe_cfg.pace,
                                    "streamed_tts": True,
                                }
                            )
                            tts_res = await synthesize_sarvam_tts(
                                p_text,
                                language=p_lang,
                                voice_id=probe_cfg.speaker,
                                model=probe_cfg.model,
                                output_audio_codec="mp3",
                                sample_rate=probe_cfg.sample_rate,
                                pace=probe_cfg.pace,
                                temperature=probe_cfg.temperature,
                                pitch=probe_cfg.pitch,
                            )
                            await safe_send(
                                {
                                    "type": "tts_audio_chunk",
                                    "conversation_id": str(conversation.id),
                                    "utterance_id": p_utt,
                                    "turn_seq": p_seq,
                                    "chunk_index": 0,
                                    "text": p_text,
                                    "text_segment": p_text,
                                    "tts_provider": "sarvam",
                                    "tts_model": probe_cfg.model,
                                    "media_type": tts_res.media_type,
                                    "voice_id": probe_cfg.speaker,
                                    "sample_rate": tts_res.sample_rate,
                                    "audio_base64": base64.b64encode(tts_res.audio_bytes).decode("ascii"),
                                    "language": p_lang,
                                    "conversation_state": "ASSISTANT_SPEAKING",
                                    "state": "speaking",
                                }
                            )
                            probe_streamed = True
                        except Exception:
                            probe_streamed = False

                    await safe_send(
                        {
                            "type": "ai_response",
                            "conversation_id": str(conversation.id),
                            "utterance_id": p_utt,
                            "turn_seq": p_seq,
                            "text": p_text,
                            "reply_words": len(p_text.split()),
                            "language": p_lang,
                            "requested_language": language_mode,
                            "tts_provider": "sarvam" if probe_streamed else ("browser" if active_tts_provider == "browser" else "sarvam"),
                            "tts_model": probe_cfg.model,
                            "voice_id": probe_cfg.speaker,
                            "streamed_tts": probe_streamed,
                            "state": "speaking",
                            "conversation_state": "ASSISTANT_SPEAKING",
                        }
                    )
                    if probe_streamed:
                        await safe_send(
                            {
                                "type": "tts_stream_end",
                                "conversation_id": str(conversation.id),
                                "utterance_id": p_utt,
                                "turn_seq": p_seq,
                                "chunk_count": 1,
                                "tts_provider": "sarvam",
                                "voice_id": probe_cfg.speaker,
                                "conversation_state": "ASSISTANT_SPEAKING",
                            }
                        )

                probe_lang = (
                    last_resolved_language
                    if last_resolved_language in SUPPORTED_LANGUAGES
                    else "Telugu"
                )
                probe_hon = resolve_customer_honorific(customer=customer)
                probe_text = get_silence_check_prompt(probe_lang, honorific=probe_hon)
                probe_utt = (payload.get("utterance_id") or "").strip() or f"utt-silence-{turn_seq + 1}"
                asyncio.create_task(_run_silence_probe_bg(probe_lang, probe_hon, probe_text, probe_utt, turn_seq))
                continue

            if msg_type == "end_session":
                await cancel_active_turn(reason="end_session")
                audio_buffer.clear()
                duration = int(payload.get("duration_seconds") or 0)
                elapsed = max(0, int(round(time.monotonic() - session_started_monotonic)))
                full_conv = conv_service.get_conversation(
                    conversation.id, include_relations=True
                )
                total_duration = max(duration, elapsed if duration == 0 else duration, full_conv.duration_seconds or 0)
                conv_service.update_conversation(
                    conversation.id,
                    ConversationUpdate(
                        status="resolved",
                        duration_seconds=total_duration,
                        ended_at=datetime.now(timezone.utc),
                    ),
                )
                msg_dicts = [
                    {"speaker": m.speaker, "content": m.content}
                    for m in full_conv.messages
                ]
                crm_insights = extract_sales_crm_insights(msg_dicts)
                if call_memory.get("website_platform"):
                    plat_tag = f"Existing website platform: {call_memory['website_platform']}"
                    cur_req = crm_insights.get("business_requirements") or ""
                    if plat_tag.lower() not in cur_req.lower():
                        crm_insights["business_requirements"] = f"{plat_tag}; {cur_req}".strip("; ")
                demo_b = call_memory.get("demo_booking") or {}
                c_state = call_memory.get("call_state") or {}
                plan_map = {"pro": "Pro Plan", "advance": "Advance Plan", "international": "International Plan"}
                if c_state.get("plan_interest") in plan_map:
                    crm_insights["recommended_plan"] = plan_map[c_state["plan_interest"]]
                if c_state.get("name"):
                    crm_insights["customer_name"] = c_state["name"]
                if demo_b.get("phone"):
                    crm_insights["customer_phone"] = demo_b["phone"]
                if c_state.get("purchase_intent") == "ready_to_buy":
                    crm_insights["lead_status"] = "Hot"
                if (
                    c_state.get("demo_status") in {"accepted", "booked"}
                    or call_memory.get("demo_state") == "booked"
                    or demo_b.get("time_label")
                    or c_state.get("demo_datetime")
                ):
                    slot_str = c_state.get("demo_datetime") or f"{demo_b.get('spoken_day_date', '')} {demo_b.get('spoken_time_natural', '')}".strip() or f"{demo_b.get('date_label', '')} {demo_b.get('time_label', '')}".strip()
                    if slot_str:
                        crm_insights["callback_preferred_time"] = slot_str
                    crm_insights["callback_requested"] = True
                    crm_insights["follow_up_status"] = "Demo Scheduled"
                    crm_insights["call_outcome"] = "Demo Scheduled"
                    crm_insights["lead_status"] = "Hot"
                summary_text = await generate_conversation_summary(
                    msg_dicts,
                    duration_seconds=total_duration,
                    language=last_resolved_language,
                )
                conv_service.upsert_summary(
                    conversation.id,
                    ConversationSummaryUpsert(
                        summary_text=summary_text,
                        resolution_status="resolved",
                        enquiry_category=crm_insights.get("business_type")
                        or (customer.enquiry_category if customer else None),
                        lead_status=crm_insights.get("lead_status"),
                        business_type=crm_insights.get("business_type"),
                        recommended_plan=crm_insights.get("recommended_plan"),
                        call_outcome=crm_insights.get("call_outcome"),
                        callback_requested=bool(crm_insights.get("callback_requested")),
                        callback_preferred_time=crm_insights.get("callback_preferred_time"),
                    ),
                )
                apply_crm_insights_to_customer(
                    db,
                    conversation.customer_id,
                    crm_insights,
                    summary_text=summary_text,
                )
                await safe_send(
                    {
                        "type": "session_ended",
                        "conversation_id": str(conversation.id),
                        "status": "resolved",
                        "conversation_state": "IDLE",
                        "summary": summary_text,
                        "crm_insights": crm_insights,
                    }
                )
                break

    except WebSocketDisconnect:
        await cancel_active_turn(reason="ws_disconnect")
        if conversation_id is not None:
            try:
                conv_svc = ConversationService(db)
                conv = conv_svc.get_conversation(
                    conversation_id, include_relations=True
                )
                if conv.status == "listening":
                    elapsed = max(0, int(round(time.monotonic() - session_started_monotonic)))
                    total_dur = max(elapsed, conv.duration_seconds or 0)
                    conv_svc.update_conversation(
                        conversation_id,
                        ConversationUpdate(
                            status="resolved",
                            duration_seconds=total_dur,
                            ended_at=datetime.now(timezone.utc),
                        ),
                    )
                    if not conv.summary:
                        msg_dicts = [
                            {"speaker": m.speaker, "content": m.content}
                            for m in conv.messages
                        ]
                        crm_insights = extract_sales_crm_insights(msg_dicts)
                        summary_text = await generate_conversation_summary(
                            msg_dicts,
                            duration_seconds=total_dur,
                            language=conv.language or "English",
                        )
                        conv_svc.upsert_summary(
                            conversation_id,
                            ConversationSummaryUpsert(
                                summary_text=summary_text,
                                resolution_status="resolved",
                                lead_status=crm_insights.get("lead_status"),
                                business_type=crm_insights.get("business_type"),
                                recommended_plan=crm_insights.get("recommended_plan"),
                                call_outcome=crm_insights.get("call_outcome"),
                                callback_requested=bool(crm_insights.get("callback_requested")),
                                callback_preferred_time=crm_insights.get("callback_preferred_time"),
                            ),
                        )
                        apply_crm_insights_to_customer(
                            db,
                            conv.customer_id,
                            crm_insights,
                            summary_text=summary_text,
                        )
            except Exception:
                pass
    finally:
        await _close_live_stt()
        await cancel_active_turn(reason="cleanup")
        audio_buffer.clear()
        db.close()
