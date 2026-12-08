"""Real-time WebSocket voice session handler, streaming pipeline, TTS endpoints, and status."""

import asyncio
import base64
from collections import deque
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Optional, Set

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
from app.services.memory_service import session_memory
from app.services.ollama_service import check_ollama_health
from app.services.settings_service import SettingsService
from app.services.tts_service import (
    TtsAdapterError,
    extract_ready_tts_segment,
    get_tts_status,
    list_piper_voices,
    synthesize_piper_wav,
    synthesize_server_tts,
)
from app.services.voice_orchestrator import (
    SUPPORTED_LANGUAGES,
    VoiceOrchestratorError,
    generate_assistant_response,
    generate_conversation_summary,
    get_llm_status,
    resolve_effective_language,
    stream_assistant_response,
    validate_language,
)
from app.services.whisper_stt_service import (
    WhisperSttError,
    get_whisper_status,
    transcribe_audio_bytes,
)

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
    detected_code: Optional[str] = None,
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
        language_override=resolved_user_lang,
        detected_code=detected_code,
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
    summary="Send Text Query to Ollama + RAG Without Active Mic WebSocket",
)
async def voice_text_chat_endpoint(
    request: Request,
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Allow authenticated chat queries to hit real Ollama + PostgreSQL RAG even when mic is idle."""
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

    try:
        result = await _run_rag_turn_and_persist(
            db=db,
            conv_service=conv_service,
            conversation_id=conversation.id,
            user_text=clean_text,
            active_language=validated_lang,
        )
    except VoiceOrchestratorError as exc:
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code=exc.code,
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
    ollama_status = await check_ollama_health()
    return {
        "status": "ok",
        "websocket_path": "/ws/voice",
        "memory_backend": session_memory.backend_name,
        "memory_enabled": app_settings.memory_enabled,
        "llm": get_llm_status(),
        "ollama": ollama_status,
        "stt": get_whisper_status(),
        "tts": get_tts_status(),
        "language": app_settings.language,
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
        "auto_detect_supported": True,
        "stt_provider": app_settings.stt_provider,
        "tts_provider": app_settings.tts_provider,
    }


@router.post(
    "/transcribe",
    summary="Transcribe Speech Audio locally with faster-whisper",
)
async def transcribe_audio_endpoint(
    audio: UploadFile = File(...),
    language: str = Form("English"),
) -> Dict[str, Any]:
    """Validate and transcribe an uploaded audio clip locally via faster-whisper."""
    try:
        validated_lang = validate_language(language, allow_auto=True)
        audio_bytes = await audio.read()
        result = await transcribe_audio_bytes(audio_bytes, language=validated_lang)
        return {"status": "ok", **result}
    except VoiceOrchestratorError as exc:
        raise AppException(
            message=exc.message,
            status_code=status.HTTP_400_BAD_REQUEST,
            code=exc.code,
        ) from exc
    except WhisperSttError as exc:
        http_status = status.HTTP_400_BAD_REQUEST
        if exc.code == "AUDIO_TOO_LARGE":
            http_status = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
        elif exc.code in {"WHISPER_UNAVAILABLE", "TRANSCRIPTION_FAILED"}:
            http_status = status.HTTP_503_SERVICE_UNAVAILABLE
        raise AppException(
            message=exc.message,
            status_code=http_status,
            code=exc.code,
        ) from exc


def _build_tts_audio_response(result: Any) -> Response:
    headers = {"X-TTS-Provider": result.provider}
    if result.voice_id:
        headers["X-TTS-Voice-Id"] = result.voice_id
    if result.sample_rate:
        headers["X-TTS-Sample-Rate"] = str(result.sample_rate)
    return Response(
        content=result.audio_bytes,
        media_type=result.media_type,
        headers=headers,
    )


def _raise_tts_http_error(exc: Exception) -> None:
    if isinstance(exc, TtsAdapterError):
        http_status = status.HTTP_503_SERVICE_UNAVAILABLE
        if exc.code in {"TEXT_TOO_LONG"}:
            http_status = status.HTTP_400_BAD_REQUEST
        elif exc.code in {"PIPER_VOICE_NOT_FOUND"}:
            http_status = status.HTTP_404_NOT_FOUND
        elif exc.code in {"PIPER_TIMEOUT"}:
            http_status = status.HTTP_504_GATEWAY_TIMEOUT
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
        message="Neural TTS service is temporarily unavailable.",
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        code="TTS_UNAVAILABLE",
        details=exc.__class__.__name__,
    ) from exc


@router.get(
    "/tts/piper/voices",
    summary="List Locally Available Piper Neural Voice Models",
)
async def list_piper_voices_endpoint(language: Optional[str] = None) -> Dict[str, Any]:
    try:
        voices = list_piper_voices(language=language)
        tts_meta = get_tts_status()
        return {
            "status": "ok",
            "provider": "piper",
            "piper_ready": tts_meta["piper_ready"],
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
    "/tts/piper",
    summary="Synthesize Offline Neural Speech Audio (WAV) via Local Piper TTS",
)
async def synthesize_piper_tts_endpoint(payload: TtsRequest) -> Response:
    try:
        result = await synthesize_piper_wav(
            payload.text,
            language=payload.language,
            voice_id=payload.voice_id,
        )
        return _build_tts_audio_response(result)
    except Exception as exc:
        _raise_tts_http_error(exc)


@router.post(
    "/tts",
    summary="Server TTS Synthesis Endpoint (Piper or configured fallback)",
)
async def synthesize_tts_endpoint(payload: TtsRequest) -> Response:
    try:
        result = await synthesize_server_tts(
            payload.text,
            language=payload.language,
            voice_id=payload.voice_id,
            provider=payload.provider,
        )
        return _build_tts_audio_response(result)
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


async def _persist_turn_messages(
    *,
    conversation_id: uuid.UUID,
    user_text: str,
    ai_text: str,
) -> None:
    """Persist completed user + AI turn messages to PostgreSQL and session memory."""
    if SessionLocal is None:
        return
    turn_db: Session = SessionLocal()
    try:
        conv_service = ConversationService(turn_db)
        conv_service.add_message(
            conversation_id,
            ConversationMessageCreate(speaker="customer", content=user_text),
        )
        conv_service.add_message(
            conversation_id,
            ConversationMessageCreate(speaker="ai", content=ai_text),
        )
        app_settings = SettingsService(turn_db).get_or_create_default()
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


async def _execute_non_streaming_query(
    *,
    safe_send: Any,
    conversation_id: uuid.UUID,
    user_text: str,
    requested_language: str,
    resolved_language: str,
    detected_code: Optional[str],
    active_tts_provider: str,
    utterance_id: str,
    turn_seq: int,
    stt_ms: Optional[float] = None,
    turn_started_at: float,
) -> Optional[str]:
    """Preserve exact single-response WebSocket frame sequence for legacy non-streaming turns."""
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
            detected_code=detected_code,
        )
    except VoiceOrchestratorError as exc:
        await safe_send(
            {
                "type": "error",
                "code": exc.code,
                "message": exc.message,
                "state": "error",
                "conversation_state": "ERROR",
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
    user_text: str,
    requested_language: str,
    resolved_language: str,
    detected_code: Optional[str],
    active_tts_provider: str,
    active_voice_id: Optional[str],
    utterance_id: str,
    turn_seq: int,
    stt_ms: Optional[float] = None,
    turn_started_at: float,
) -> Optional[str]:
    """Stream Ollama tokens live and pipeline incremental Piper sentence WAV chunks over WS."""
    if is_cancelled() or SessionLocal is None:
        return None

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
    tts_queue: asyncio.Queue = asyncio.Queue()
    tts_worker_task: Optional[asyncio.Task] = None
    tts_stats: Dict[str, Any] = {
        "chunk_count": 0,
        "total_tts_ms": 0.0,
        "failed": False,
        "failure_reason": "",
    }
    resolved_lang_holder = [resolved_language]

    try:
        app_settings = SettingsService(turn_db).get_or_create_default()
        history = (
            session_memory.get_history(
                str(conversation_id), max_turns=app_settings.memory_window_turns
            )
            if app_settings.memory_enabled
            else []
        )

        tts_meta = get_tts_status()
        use_server_piper = (
            active_tts_provider == "piper" and bool(tts_meta.get("piper_ready"))
        )

        async def _tts_worker() -> None:
            while True:
                item = await tts_queue.get()
                try:
                    if item is None or is_cancelled():
                        return
                    chunk_idx, seg_text = item
                    if not seg_text or tts_stats["failed"]:
                        continue
                    try:
                        tts_res = await synthesize_piper_wav(
                            seg_text,
                            language=resolved_lang_holder[0],
                            voice_id=active_voice_id,
                        )
                    except (TtsAdapterError, VoiceOrchestratorError, ValueError) as exc:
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
                    await safe_send(
                        {
                            "type": "tts_audio_chunk",
                            "conversation_id": str(conversation_id),
                            "utterance_id": utterance_id,
                            "turn_seq": turn_seq,
                            "chunk_index": chunk_idx,
                            "text": seg_text,
                            "media_type": tts_res.media_type,
                            "voice_id": tts_res.voice_id,
                            "sample_rate": tts_res.sample_rate,
                            "tts_ms": round(seg_ms, 1),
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

        if use_server_piper:
            tts_worker_task = asyncio.create_task(_tts_worker())

        sentence_buf = ""
        next_chunk_idx = 0
        final_result: Optional[Dict[str, Any]] = None

        async for ev in stream_assistant_response(
            turn_db,
            query=user_text,
            history=history,
            language_override=resolved_language,
            detected_code=detected_code,
        ):
            if is_cancelled():
                return None

            ev_type = ev.get("event")
            if ev_type == "rag_ready":
                resolved_lang_holder[0] = ev["language"]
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
                        "rag_ms": ev["rag_ms"],
                        "tts_provider": "piper" if use_server_piper else "browser",
                        "streamed_tts": use_server_piper,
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
            elif ev_type == "delta":
                delta_text = ev["text"]
                await safe_send(
                    {
                        "type": "ai_text_delta",
                        "conversation_id": str(conversation_id),
                        "utterance_id": utterance_id,
                        "turn_seq": turn_seq,
                        "delta": delta_text,
                    }
                )
                if use_server_piper and not tts_stats["failed"]:
                    sentence_buf += delta_text
                    while True:
                        seg, sentence_buf = extract_ready_tts_segment(
                            sentence_buf, flush=False
                        )
                        if not seg:
                            break
                        await tts_queue.put((next_chunk_idx, seg))
                        next_chunk_idx += 1
            elif ev_type == "complete":
                final_result = ev
                break

        if is_cancelled() or final_result is None:
            return None

        if use_server_piper and not tts_stats["failed"]:
            tail_seg, _ = extract_ready_tts_segment(sentence_buf, flush=True)
            if tail_seg:
                await tts_queue.put((next_chunk_idx, tail_seg))
                next_chunk_idx += 1
            await tts_queue.put(None)

        await _persist_turn_messages(
            conversation_id=conversation_id,
            user_text=user_text,
            ai_text=final_result["text"],
        )

        if tts_worker_task is not None:
            await tts_worker_task
            tts_worker_task = None

        if is_cancelled():
            return None

        tts_ms_val = (
            round(tts_stats["total_tts_ms"], 1) if use_server_piper else None
        )
        total_ms = round((time.perf_counter() - turn_started_at) * 1000.0, 1)
        effective_tts_mode = (
            "browser"
            if (not use_server_piper or tts_stats["failed"])
            else "piper"
        )

        await safe_send(
            {
                "type": "ai_response",
                "conversation_id": str(conversation_id),
                "utterance_id": utterance_id,
                "turn_seq": turn_seq,
                "text": final_result["text"],
                "mode": final_result["mode"],
                "model": final_result.get("model"),
                "grounded": final_result.get("grounded", False),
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
                    "rag_ms": final_result.get("rag_ms"),
                    "llm_first_token_ms": final_result.get("llm_first_token_ms"),
                    "llm_ms": final_result.get("llm_ms"),
                    "tts_ms": tts_ms_val,
                    "total_ms": total_ms,
                },
                "tts_provider": effective_tts_mode,
                "streamed_tts": use_server_piper and not tts_stats["failed"],
                "tts_chunk_count": tts_stats["chunk_count"],
                "state": "speaking",
                "conversation_state": "ASSISTANT_SPEAKING",
            }
        )

        if use_server_piper and not tts_stats["failed"]:
            await safe_send(
                {
                    "type": "tts_stream_end",
                    "conversation_id": str(conversation_id),
                    "utterance_id": utterance_id,
                    "turn_seq": turn_seq,
                    "chunk_count": tts_stats["chunk_count"],
                    "tts_ms": tts_ms_val,
                    "total_ms": total_ms,
                    "conversation_state": "ASSISTANT_SPEAKING",
                }
            )
        return final_result["language"]
    except VoiceOrchestratorError as exc:
        if not is_cancelled():
            await safe_send(
                {
                    "type": "error",
                    "code": exc.code,
                    "message": exc.message,
                    "state": "error",
                    "conversation_state": "ERROR",
                    "utterance_id": utterance_id,
                    "turn_seq": turn_seq,
                }
            )
        return None
    except asyncio.CancelledError:
        raise
    finally:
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
    ws_send_lock = asyncio.Lock()
    active_turn_task: Optional[asyncio.Task] = None
    active_utterance_id: Optional[str] = None
    active_audio_utterance_id: Optional[str] = None
    turn_seq = 0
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

    async def cancel_active_turn(reason: str = "interrupted") -> Optional[str]:
        nonlocal active_turn_task, active_utterance_id
        prev_id = active_utterance_id
        if prev_id:
            _track_cancelled(prev_id)
        if active_turn_task is not None and not active_turn_task.done():
            active_turn_task.cancel()
            try:
                await active_turn_task
            except (asyncio.CancelledError, Exception):
                pass
        active_turn_task = None
        active_utterance_id = None
        return prev_id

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
        active_voice_id = (query_params.get("voice_id") or "").strip() or None

        tts_status_meta = get_tts_status()
        requested_tts = (query_params.get("tts_provider") or "").strip().lower()
        active_tts_provider = (
            requested_tts
            if requested_tts in {"piper", "browser"}
            else tts_status_meta["provider"]
        )
        if active_tts_provider == "piper" and not tts_status_meta["piper_ready"]:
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
            language_mode if language_mode in SUPPORTED_LANGUAGES else "English"
        )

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
                        "speaker": "Customer" if m.speaker == "customer" else "HEITS AI",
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
                    channel="web_voice",
                    status="listening",
                    language=last_resolved_language,
                    enquiry_category=customer.enquiry_category or "Voice Assistant",
                )
            )
        else:
            customer = CustomerRepository(db).get_by_id(conversation.customer_id)

        conversation_id = conversation.id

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
                "stt": get_whisper_status(),
                "tts": get_tts_status(),
                "language": language_mode,
                "resolved_language": last_resolved_language,
                "bcp47": SUPPORTED_LANGUAGES[last_resolved_language]["bcp47"],
                "supported_languages": [*SUPPORTED_LANGUAGES.keys(), "Auto"],
                "stream_enabled": stream_enabled,
                "conversation_state": "LISTENING",
            }
        )

        async def _spawn_voice_or_text_turn(
            *,
            utt_id: str,
            seq: int,
            raw_audio: Optional[bytes] = None,
            user_text: Optional[str] = None,
            requested_lang: str,
            fallback_lang: str,
            use_stream: bool,
            voice_id: Optional[str],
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

                if raw_audio is not None:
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
                        stt_result = await transcribe_audio_bytes(
                            raw_audio,
                            language=requested_lang,
                            fallback_language=fallback_lang,
                        )
                    except WhisperSttError as exc:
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
                                "message": exc.message,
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

                    await safe_send(
                        {
                            "type": "transcription",
                            "conversation_id": str(conversation.id),
                            "utterance_id": utt_id,
                            "turn_seq": seq,
                            "text": user_text,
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

                if requested_lang == "Auto":
                    resolved_lang = resolve_effective_language(
                        "Auto",
                        text_sample=user_text,
                        detected_code=detected_code,
                        fallback_language=fallback_lang,
                    )
                else:
                    resolved_lang = requested_lang

                if use_stream:
                    updated_lang = await _execute_streaming_query(
                        safe_send=safe_send,
                        is_cancelled=_is_cancelled,
                        conversation_id=conversation.id,
                        user_text=user_text,
                        requested_language=requested_lang,
                        resolved_language=resolved_lang,
                        detected_code=detected_code,
                        active_tts_provider=active_tts_provider,
                        active_voice_id=voice_id,
                        utterance_id=utt_id,
                        turn_seq=seq,
                        stt_ms=stt_ms,
                        turn_started_at=turn_started_at,
                    )
                else:
                    updated_lang = await _execute_non_streaming_query(
                        safe_send=safe_send,
                        conversation_id=conversation.id,
                        user_text=user_text,
                        requested_language=requested_lang,
                        resolved_language=resolved_lang,
                        detected_code=detected_code,
                        active_tts_provider=active_tts_provider,
                        utterance_id=utt_id,
                        turn_seq=seq,
                        stt_ms=stt_ms,
                        turn_started_at=turn_started_at,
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
                if len(audio_buffer) + len(chunk) > settings.WHISPER_MAX_AUDIO_BYTES:
                    audio_buffer.clear()
                    audio_overflow = True
                    await safe_send(
                        {
                            "type": "error",
                            "code": "AUDIO_TOO_LARGE",
                            "message": (
                                f"Audio recording exceeds maximum size of "
                                f"{settings.WHISPER_MAX_AUDIO_BYTES // (1024 * 1024)} MB."
                            ),
                            "state": "listening",
                            "conversation_state": "LISTENING",
                            "recoverable": True,
                        }
                    )
                    continue

                if not audio_overflow:
                    audio_buffer.extend(chunk)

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
                if next_provider not in {"piper", "browser"}:
                    await safe_send(
                        {
                            "type": "error",
                            "code": "INVALID_TTS_PROVIDER",
                            "message": "TTS provider must be 'piper' or 'browser'.",
                        }
                    )
                    continue
                if next_provider == "piper" and not get_tts_status()["piper_ready"]:
                    active_tts_provider = "browser"
                    await safe_send(
                        {
                            "type": "tts_provider_updated",
                            "provider": "browser",
                            "fallback": True,
                            "message": "Local Piper models are unavailable; using browser SpeechSynthesis.",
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

            if msg_type == "interrupt":
                target_id = payload.get("utterance_id") or active_audio_utterance_id
                _track_cancelled(target_id)
                active_audio_utterance_id = None
                audio_buffer.clear()
                audio_overflow = False
                cancelled_prev = await cancel_active_turn(reason="client_interrupt")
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
                    active_voice_id = (payload.get("voice_id") or "").strip() or None

                await cancel_active_turn(reason="new_audio_start")
                audio_buffer.clear()
                audio_overflow = False
                req_utt_id = (payload.get("utterance_id") or "").strip() or f"utt-{turn_seq + 1}"
                active_audio_utterance_id = req_utt_id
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
                audio_buffer.clear()
                req_utt_id = (
                    (payload.get("utterance_id") or "").strip()
                    or active_audio_utterance_id
                    or f"utt-{turn_seq + 1}"
                )
                active_audio_utterance_id = None

                if not _track_processed(req_utt_id):
                    continue

                if not raw_audio:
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

                await cancel_active_turn(reason="superseded_by_audio_end")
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
                        raw_audio=raw_audio,
                        user_text=None,
                        requested_lang=req_language,
                        fallback_lang=last_resolved_language,
                        use_stream=use_stream,
                        voice_id=req_voice,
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

            if msg_type == "end_session":
                await cancel_active_turn(reason="end_session")
                audio_buffer.clear()
                duration = int(payload.get("duration_seconds") or 0)
                full_conv = conv_service.get_conversation(
                    conversation.id, include_relations=True
                )
                total_duration = max(duration, full_conv.duration_seconds or 0)
                conv_service.update_conversation(
                    conversation.id,
                    ConversationUpdate(
                        status="resolved",
                        duration_seconds=total_duration,
                        ended_at=datetime.now(timezone.utc),
                    ),
                )
                summary_text = await generate_conversation_summary(
                    [
                        {"speaker": m.speaker, "content": m.content}
                        for m in full_conv.messages
                    ],
                    duration_seconds=total_duration,
                    language=last_resolved_language,
                )
                conv_service.upsert_summary(
                    conversation.id,
                    ConversationSummaryUpsert(
                        summary_text=summary_text,
                        resolution_status="resolved",
                        enquiry_category=customer.enquiry_category if customer else None,
                    ),
                )
                await safe_send(
                    {
                        "type": "session_ended",
                        "conversation_id": str(conversation.id),
                        "status": "resolved",
                        "conversation_state": "IDLE",
                        "summary": summary_text,
                    }
                )
                break

    except WebSocketDisconnect:
        await cancel_active_turn(reason="ws_disconnect")
        if conversation_id is not None:
            try:
                conv = ConversationService(db).get_conversation(
                    conversation_id, include_relations=False
                )
                if conv.status == "listening":
                    ConversationService(db).update_conversation(
                        conversation_id,
                        ConversationUpdate(
                            status="resolved", ended_at=datetime.now(timezone.utc)
                        ),
                    )
            except Exception:
                pass
    finally:
        await cancel_active_turn(reason="cleanup")
        audio_buffer.clear()
        db.close()
