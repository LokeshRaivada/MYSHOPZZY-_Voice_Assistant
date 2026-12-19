"""Exotel AgentStream bidirectional media WebSocket endpoint (/ws/exotel/media)."""

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import SessionLocal
from app.models.call_session import CallSession
from app.models.customer import Customer
from app.services.call_orchestrator import (
    GREETING_TEXTS,
    build_initial_greeting,
    build_post_call_summary,
    generate_telephone_reply,
    stream_exotel_speech_pcm,
    stream_telephone_reply,
    synthesize_exotel_chunks,
)
from app.services.memory_service import compact_history_turns
from app.services.sarvam_tts_service import (
    extract_ready_tts_segment,
    resolve_active_cloned_voice,
    resolve_telephony_speaker,
)
from app.services.settings_service import SettingsService
from app.services.telephony.base_provider import TelephonyAuthError
from app.services.telephony.call_audio_service import (
    analyze_pcm_speech_frame,
    decode_base64_pcm,
    encode_pcm_base64,
    pcm_rms_energy,
)
from app.services.telephony.call_session_service import CallSessionService
from app.services.telephony.exotel_provider import exotel_provider
from app.services.telephony.stt_service import (
    SpeechToTextError,
    create_telephone_stt_stream,
    transcribe_telephone_pcm,
)
from app.services.voice_orchestrator import (
    SUPPORTED_LANGUAGES,
    VoiceOrchestratorError,
    analyze_multilingual_turn,
    build_gemini_unavailable_fallback,
    resolve_customer_honorific,
    resolve_effective_language,
)

logger = logging.getLogger("heits.telephony.ws")
call_ws_router = APIRouter(tags=["Exotel Media WebSocket"])

_ORIG_TRANSCRIBE_PCM = transcribe_telephone_pcm
_ORIG_SYNTH_CHUNKS = synthesize_exotel_chunks

SPEECH_RMS_THRESHOLD = 250.0
BARGE_IN_RMS_THRESHOLD = 950.0
BARGE_IN_REQUIRED_FRAMES = 4
BARGE_IN_MIN_DURATION_SECONDS = 0.15
BARGE_IN_ECHO_GUARD_SECONDS = 0.25
ECHO_TAIL_GUARD_SECONDS = 0.18
SILENCE_FLUSH_SECONDS = 0.52
MAX_UTTERANCE_BYTES = 16000 * 12  # 12s max at 8kHz 16-bit mono

DTMF_LANGUAGE_MAP = {
    "1": "English",
    "2": "Telugu",
    "3": "Hindi",
}


@call_ws_router.websocket("/ws/exotel/media")
async def exotel_media_websocket(websocket: WebSocket) -> None:
    """Bidirectional WebSocket handler compatible with Exotel AgentStream Voicebot Applet."""
    try:
        exotel_provider.verify_request_auth(
            authorization_header=websocket.headers.get("authorization"),
            query_params=dict(websocket.query_params),
        )
    except TelephonyAuthError:
        await websocket.close(code=1008, reason="Unauthorized telephony stream")
        return

    await websocket.accept()

    if SessionLocal is None:
        await websocket.close(code=1011, reason="Database not configured")
        return

    db: Session = SessionLocal()
    session_service = CallSessionService(db)
    call_session: Optional[CallSession] = None
    stream_sid: Optional[str] = None
    sample_rate = 8000
    active_language = "Auto"
    active_call_voice_id = resolve_telephony_speaker("Telugu")
    language_locked_by_dtmf = False
    caller_customer_name: Optional[str] = None
    caller_customer_id = None
    matched_cust: Optional[Customer] = None
    escalation_status = "none"

    speech_buffer = bytearray()
    pre_roll_pcm = bytearray()
    barge_in_ring_pcm = bytearray()
    speech_active = False
    silence_frames = 0
    barge_in_frames = 0
    barge_in_accumulated_s = 0.0
    noise_floor_rms = 75.0
    bot_echo_peak_rms = 0.0

    bot_speaking = False
    bot_speech_started_at = 0.0
    playback_expected_end_ts = 0.0
    echo_cooldown_until = 0.0
    active_mark_label: Optional[str] = None

    playback_task: Optional[asyncio.Task] = None
    active_turn_task: Optional[asyncio.Task] = None
    transcript_history: List[Dict[str, str]] = []
    turn_counter = 0
    completed_persisted = False

    # Live streaming STT state for overlapping recognition during caller speech
    live_stt_session: Optional[Any] = None
    live_stt_failed = False

    async def close_live_stt() -> None:
        nonlocal live_stt_session
        if live_stt_session is not None:
            try:
                await live_stt_session.__aexit__(None, None, None)
            except Exception:
                pass
            live_stt_session = None

    async def ensure_live_stt() -> Optional[Any]:
        nonlocal live_stt_session, live_stt_failed
        if live_stt_failed or transcribe_telephone_pcm is not _ORIG_TRANSCRIBE_PCM:
            return None
        if live_stt_session is not None:
            return live_stt_session
        sess = create_telephone_stt_stream(
            sample_rate=sample_rate,
            language=active_language,
            db=db,
        )
        if sess is None:
            return None
        try:
            await sess.__aenter__()
            live_stt_session = sess
            if pre_roll_pcm:
                await live_stt_session.send_audio(bytes(pre_roll_pcm), sample_rate=sample_rate)
            return live_stt_session
        except Exception:
            live_stt_failed = True
            return None

    async def finalize_call() -> None:
        nonlocal completed_persisted
        if completed_persisted or call_session is None:
            return
        completed_persisted = True
        await close_live_stt()
        completed = session_service.complete_call(
            call_session, status_value="completed"
        )
        summary_payload = await build_post_call_summary(
            transcript_history,
            duration_seconds=completed.duration_seconds,
            language=active_language,
            escalation_status=escalation_status,
        )
        session_service.save_summary(call_session.id, **summary_payload)

    def _register_sent_pcm_duration(byte_len: int) -> None:
        nonlocal playback_expected_end_ts
        dur_s = float(byte_len) / max(1, sample_rate * 2)
        now = time.monotonic()
        playback_expected_end_ts = max(now, playback_expected_end_ts) + dur_s

    def _is_bot_audio_playing_or_echoing() -> bool:
        now = time.monotonic()
        if bot_speaking:
            return True
        if now < playback_expected_end_ts + ECHO_TAIL_GUARD_SECONDS:
            return True
        if now < echo_cooldown_until:
            return True
        return False

    async def send_bot_audio(text: str, lang: str, mark_label: str) -> None:
        nonlocal bot_speaking, bot_speech_started_at, active_mark_label
        if not stream_sid:
            return
        bot_speaking = True
        bot_speech_started_at = time.monotonic()
        active_mark_label = mark_label
        if call_session is not None:
            session_service.update_live_state(
                call_session, ai_state="speaking", audio_active=True, language=lang
            )
        try:
            use_patched_synth = synthesize_exotel_chunks is not _ORIG_SYNTH_CHUNKS
            if not use_patched_synth and not settings.TELEPHONY_USE_CLONED_VOICE and (settings.SARVAM_API_KEY or "").strip():
                async def _single_seg() -> AsyncIterator[str]:
                    yield text

                sent_any = False
                try:
                    async for pcm_chunk in stream_exotel_speech_pcm(
                        _single_seg(),
                        language=lang,
                        target_sample_rate=sample_rate,
                        voice_id=active_call_voice_id,
                    ):
                        if not bot_speaking:
                            break
                        sent_any = True
                        _register_sent_pcm_duration(len(pcm_chunk))
                        await websocket.send_json(
                            exotel_provider.build_media_message(
                                stream_sid, encode_pcm_base64(pcm_chunk)
                            )
                        )
                except Exception as exc:
                    if not sent_any:
                        logger.warning("Exotel WS greeting fallback (%s)", exc.__class__.__name__)
                        chunks_b64 = await synthesize_exotel_chunks(
                            text, language=lang, target_sample_rate=sample_rate, db=db
                        )
                        for chunk_b64 in chunks_b64:
                            if not bot_speaking:
                                break
                            _register_sent_pcm_duration(len(decode_base64_pcm(chunk_b64)))
                            await websocket.send_json(
                                exotel_provider.build_media_message(stream_sid, chunk_b64)
                            )
            else:
                active_clone = (
                    resolve_active_cloned_voice(db)
                    if settings.TELEPHONY_USE_CLONED_VOICE
                    else None
                )
                if active_clone and synthesize_exotel_chunks is _ORIG_SYNTH_CHUNKS:
                    chunks_b64 = await synthesize_exotel_chunks(
                        text,
                        language=lang,
                        target_sample_rate=sample_rate,
                        db=db,
                        cloned_voice_id=active_clone["voice_id"],
                    )
                else:
                    chunks_b64 = await synthesize_exotel_chunks(
                        text, language=lang, target_sample_rate=sample_rate
                    )
                for chunk_b64 in chunks_b64:
                    if not bot_speaking:
                        break
                    _register_sent_pcm_duration(len(decode_base64_pcm(chunk_b64)))
                    await websocket.send_json(
                        exotel_provider.build_media_message(stream_sid, chunk_b64)
                    )
                    await asyncio.sleep(0.01)

            if bot_speaking:
                await websocket.send_json(
                    exotel_provider.build_mark_message(stream_sid, mark_label)
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Exotel TTS playback error (%s)", exc.__class__.__name__)
            bot_speaking = False
            if call_session is not None:
                session_service.update_live_state(
                    call_session, ai_state="listening", audio_active=True
                )

    async def trigger_barge_in() -> None:
        nonlocal bot_speaking, playback_task, active_turn_task, playback_expected_end_ts, echo_cooldown_until, active_mark_label
        if active_turn_task and not active_turn_task.done():
            active_turn_task.cancel()
            try:
                await active_turn_task
            except (asyncio.CancelledError, Exception):
                pass
            active_turn_task = None
        if playback_task and not playback_task.done():
            playback_task.cancel()
            try:
                await playback_task
            except (asyncio.CancelledError, Exception):
                pass
            playback_task = None
        bot_speaking = False
        active_mark_label = None
        playback_expected_end_ts = 0.0
        echo_cooldown_until = 0.0
        bot_echo_peak_rms = 0.0
        silence_frames = 0
        if stream_sid:
            await websocket.send_json(exotel_provider.build_clear_message(stream_sid))
        if call_session is not None:
            session_service.update_live_state(
                call_session, ai_state="listening", audio_active=True
            )

    async def process_caller_utterance(pcm_bytes: bytes, stt_sess: Optional[Any] = None) -> None:
        nonlocal active_language, escalation_status, playback_task, turn_counter
        nonlocal bot_speaking, bot_speech_started_at, active_mark_label
        if call_session is None or not pcm_bytes:
            if stt_sess is not None:
                try:
                    await stt_sess.__aexit__(None, None, None)
                except Exception:
                    pass
            return

        turn_t0 = time.perf_counter()
        session_service.update_live_state(
            call_session, ai_state="processing", audio_active=False
        )

        transcript: Optional[str] = None
        detected_lang: Optional[str] = None
        if stt_sess is not None:
            try:
                transcript, detected_lang = await stt_sess.flush_and_collect(timeout_seconds=1.6)
            except Exception:
                transcript = None
            finally:
                try:
                    await stt_sess.__aexit__(None, None, None)
                except Exception:
                    pass

        if not transcript:
            try:
                transcript = await transcribe_telephone_pcm(
                    pcm_bytes, sample_rate=sample_rate, language=active_language
                )
            except SpeechToTextError as exc:
                logger.warning("Telephone STT failed: %s", exc.code)
                session_service.update_live_state(
                    call_session, ai_state="listening", audio_active=True
                )
                return

        stt_ms = round((time.perf_counter() - turn_t0) * 1000.0, 1)
        if not transcript:
            session_service.update_live_state(
                call_session, ai_state="listening", audio_active=True
            )
            return

        if not language_locked_by_dtmf:
            turn_lang = analyze_multilingual_turn(
                transcript,
                requested_language=active_language,
                detected_code=detected_lang,
                fallback_language=active_language,
            )
            inferred_lang = turn_lang.get("response_language")
            if inferred_lang in SUPPORTED_LANGUAGES:
                active_language = inferred_lang

        session_service.append_transcript(
            call_session.id,
            speaker="customer",
            message_text=transcript,
            language=active_language,
        )
        transcript_history.append({"speaker": "customer", "content": transcript})

        raw_hist = [
            {
                "role": "customer" if h["speaker"] == "customer" else "ai",
                "content": h["content"],
            }
            for h in transcript_history[:-1]
        ]
        conv_history = compact_history_turns(raw_hist, recent_turns=3)

        # Stream Gemini -> streaming Bulbul V4 Flash linear16 8kHz PCM directly when using live synthesis
        use_streaming_pipeline = (
            synthesize_exotel_chunks is _ORIG_SYNTH_CHUNKS
            and not settings.TELEPHONY_USE_CLONED_VOICE
            and bool((settings.SARVAM_API_KEY or "").strip())
            and bool((settings.GEMINI_API_KEY or "").strip())
        )

        if use_streaming_pipeline:
            turn_counter += 1
            turn_label = f"turn-{turn_counter}"
            seg_queue: asyncio.Queue[Optional[str]] = asyncio.Queue(maxsize=24)
            first_audio_ms: Optional[float] = None
            stream_meta: Dict[str, Any] = {}
            full_reply_text = ""

            async def _seg_iter() -> AsyncIterator[str]:
                while True:
                    seg = await seg_queue.get()
                    if seg is None:
                        return
                    yield seg

            async def _stream_tts_sender(target_lang: str) -> None:
                nonlocal first_audio_ms, bot_speaking, bot_speech_started_at, active_mark_label
                if not stream_sid:
                    return
                bot_speaking = True
                bot_speech_started_at = time.monotonic()
                active_mark_label = turn_label
                session_service.update_live_state(
                    call_session, ai_state="speaking", audio_active=True, language=target_lang
                )
                try:
                    async for pcm_chunk in stream_exotel_speech_pcm(
                        _seg_iter(),
                        language=target_lang,
                        target_sample_rate=sample_rate,
                        voice_id=active_call_voice_id,
                    ):
                        if not bot_speaking:
                            break
                        if first_audio_ms is None:
                            first_audio_ms = round((time.perf_counter() - turn_t0) * 1000.0, 1)
                        _register_sent_pcm_duration(len(pcm_chunk))
                        await websocket.send_json(
                            exotel_provider.build_media_message(
                                stream_sid, encode_pcm_base64(pcm_chunk)
                            )
                        )
                    if bot_speaking:
                        await websocket.send_json(
                            exotel_provider.build_mark_message(stream_sid, turn_label)
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Exotel streaming TTS failed (%s)", exc.__class__.__name__)
                    bot_speaking = False

            tts_sender_task: Optional[asyncio.Task] = None
            sentence_buf = ""
            seg_idx = 0
            try:
                async for ev in stream_telephone_reply(
                    db,
                    caller_text=transcript,
                    history=conv_history,
                    language=active_language if language_locked_by_dtmf else "Auto",
                    customer_id=caller_customer_id,
                    customer_name=caller_customer_name,
                    fallback_language=active_language if active_language in SUPPORTED_LANGUAGES else "Telugu",
                ):
                    ev_type = ev.get("event")
                    if ev_type == "rag_ready":
                        stream_meta = ev
                        active_language = ev["language"]
                        if ev.get("escalation_status") != "none":
                            escalation_status = ev["escalation_status"]
                        tts_sender_task = asyncio.create_task(_stream_tts_sender(active_language))
                    elif ev_type == "delta":
                        sentence_buf += ev.get("text", "")
                        while True:
                            seg, sentence_buf = extract_ready_tts_segment(
                                sentence_buf,
                                flush=False,
                                is_first_segment=(seg_idx == 0),
                            )
                            if not seg:
                                break
                            await seg_queue.put(seg)
                            seg_idx += 1
                    elif ev_type == "complete":
                        stream_meta = ev
                        full_reply_text = ev.get("text", "")
                        tail_seg, _ = extract_ready_tts_segment(sentence_buf, flush=True)
                        if tail_seg:
                            await seg_queue.put(tail_seg)
                        await seg_queue.put(None)
                        break

                if tts_sender_task is not None:
                    await tts_sender_task
            except asyncio.CancelledError:
                await seg_queue.put(None)
                if tts_sender_task and not tts_sender_task.done():
                    tts_sender_task.cancel()
                    try:
                        await tts_sender_task
                    except (asyncio.CancelledError, Exception):
                        pass
                raise
            except VoiceOrchestratorError as exc:
                await seg_queue.put(None)
                if tts_sender_task and not tts_sender_task.done():
                    tts_sender_task.cancel()
                    try:
                        await tts_sender_task
                    except (asyncio.CancelledError, Exception):
                        pass
                logger.warning(
                    "EXOTEL_GEMINI_FALLBACK call_sid=%s request_id=%s model=%s status=%s reason=%s latency_ms=%s code=%s",
                    call_session.exotel_call_sid if call_session else None,
                    getattr(exc, "request_id", None),
                    getattr(exc, "model", None) or settings.GEMINI_MODEL,
                    getattr(exc, "status_code", None),
                    getattr(exc, "failure_reason", None) or exc.code.lower(),
                    getattr(exc, "latency_ms", None),
                    exc.code,
                )
                fb_lang = getattr(exc, "language", None) or (
                    active_language if active_language in SUPPORTED_LANGUAGES else "Telugu"
                )
                fb_hon = resolve_customer_honorific(customer=matched_cust, customer_name=caller_customer_name)
                fb_text = getattr(exc, "fallback_text", None) or build_gemini_unavailable_fallback(
                    language=fb_lang,
                    honorific=fb_hon,
                    code=exc.code,
                )
                session_service.append_transcript(
                    call_session.id,
                    speaker="ai",
                    message_text=fb_text,
                    language=fb_lang,
                )
                transcript_history.append({"speaker": "ai", "content": fb_text})
                playback_task = asyncio.create_task(
                    send_bot_audio(fb_text, fb_lang, f"fallback-{turn_counter}")
                )
                await playback_task
                return
            except Exception as exc:
                await seg_queue.put(None)
                if tts_sender_task and not tts_sender_task.done():
                    tts_sender_task.cancel()
                    try:
                        await tts_sender_task
                    except (asyncio.CancelledError, Exception):
                        pass
                logger.warning("Telephone streaming turn error: %s", exc.__class__.__name__)
                session_service.update_live_state(
                    call_session, ai_state="error", audio_active=False
                )
                return

            if full_reply_text:
                session_service.append_transcript(
                    call_session.id,
                    speaker="ai",
                    message_text=full_reply_text,
                    language=active_language,
                )
                transcript_history.append({"speaker": "ai", "content": full_reply_text})

            total_ms = round((time.perf_counter() - turn_t0) * 1000.0, 1)
            reply_words = len((full_reply_text or "").split())
            logger.info(
                "EXOTEL_TURN_METRICS call_sid=%s lang=%s model=%s speaker=%s reply_words=%s route=%s stt_ms=%s rag_ms=%s llm_first_tok_ms=%s first_audio_ms=%s total_ms=%s",
                call_session.exotel_call_sid if call_session else None,
                active_language,
                settings.SARVAM_TTS_MODEL,
                active_call_voice_id,
                reply_words,
                stream_meta.get("intent_route"),
                stt_ms,
                stream_meta.get("rag_ms"),
                stream_meta.get("llm_first_token_ms"),
                first_audio_ms,
                total_ms,
            )
            return

        # Unary / patched-hook fallback path (fully backwards-compatible with unit tests)
        try:
            reply = await generate_telephone_reply(
                db,
                caller_text=transcript,
                history=conv_history,
                language=active_language if language_locked_by_dtmf else "Auto",
                customer_id=caller_customer_id,
                customer_name=caller_customer_name,
                fallback_language=active_language if active_language in SUPPORTED_LANGUAGES else "Telugu",
            )
        except VoiceOrchestratorError as exc:
            logger.warning(
                "EXOTEL_GEMINI_FALLBACK call_sid=%s request_id=%s model=%s status=%s reason=%s latency_ms=%s code=%s",
                call_session.exotel_call_sid if call_session else None,
                getattr(exc, "request_id", None),
                getattr(exc, "model", None) or settings.GEMINI_MODEL,
                getattr(exc, "status_code", None),
                getattr(exc, "failure_reason", None) or exc.code.lower(),
                getattr(exc, "latency_ms", None),
                exc.code,
            )
            fb_lang = getattr(exc, "language", None) or (
                active_language if active_language in SUPPORTED_LANGUAGES else "Telugu"
            )
            fb_hon = resolve_customer_honorific(customer=matched_cust, customer_name=caller_customer_name)
            fb_text = getattr(exc, "fallback_text", None) or build_gemini_unavailable_fallback(
                language=fb_lang,
                honorific=fb_hon,
                code=exc.code,
            )
            session_service.append_transcript(
                call_session.id,
                speaker="ai",
                message_text=fb_text,
                language=fb_lang,
            )
            transcript_history.append({"speaker": "ai", "content": fb_text})
            turn_counter += 1
            playback_task = asyncio.create_task(
                send_bot_audio(fb_text, fb_lang, f"fallback-{turn_counter}")
            )
            await playback_task
            return
        except Exception as exc:
            logger.warning("Telephone orchestrator error: %s", exc.__class__.__name__)
            session_service.update_live_state(
                call_session, ai_state="error", audio_active=False
            )
            return

        active_language = reply["language"]
        if reply.get("escalation_status") != "none":
            escalation_status = reply["escalation_status"]

        session_service.append_transcript(
            call_session.id,
            speaker="ai",
            message_text=reply["text"],
            language=active_language,
        )
        transcript_history.append({"speaker": "ai", "content": reply["text"]})

        turn_counter += 1
        playback_task = asyncio.create_task(
            send_bot_audio(reply["text"], active_language, f"turn-{turn_counter}")
        )
        await playback_task

    try:
        app_settings = SettingsService(db).get_or_create_default()
        qp_lang = (websocket.query_params.get("language") or "").strip()
        if qp_lang in SUPPORTED_LANGUAGES:
            active_language = qp_lang
            language_locked_by_dtmf = True
        else:
            active_language = "Auto"
        greet_language = active_language if active_language in SUPPORTED_LANGUAGES else "Telugu"
        active_call_voice_id = resolve_telephony_speaker(greet_language)

        while True:
            raw_msg = await websocket.receive_text()
            try:
                ev = exotel_provider.parse_ws_event(raw_msg)
            except (json.JSONDecodeError, ValueError):
                continue

            if ev.event_type == "connected":
                continue

            if ev.event_type == "start":
                stream_sid = ev.stream_sid
                sample_rate = ev.sample_rate or 8000
                call_sid = (
                    ev.call_sid
                    or websocket.query_params.get("call_sid")
                    or f"EXOTEL-{stream_sid}"
                )
                call_session = session_service.attach_stream(
                    call_sid=call_sid,
                    stream_sid=stream_sid or "",
                    caller_number=ev.caller_number,
                    destination_number=ev.destination_number,
                    sample_rate=sample_rate,
                    default_language=active_language,
                )
                matched_cust = None
                if ev.caller_number:
                    matched_cust = (
                        db.query(Customer)
                        .filter(Customer.phone == ev.caller_number)
                        .first()
                    )
                    if matched_cust is not None:
                        caller_customer_id = matched_cust.id
                        caller_customer_name = matched_cust.name

                greeting_lang = active_language if active_language in SUPPORTED_LANGUAGES else "Telugu"
                active_language = call_session.selected_language
                if not language_locked_by_dtmf and active_language not in {"Telugu", "Hindi"}:
                    active_language = "Telugu"
                    greet_language = "Telugu"
                else:
                    greet_language = greeting_lang
                active_call_voice_id = resolve_telephony_speaker(greet_language)

                greeting = build_initial_greeting(
                    language=greet_language,
                    call_direction="inbound",
                    customer_name=caller_customer_name,
                    customer=matched_cust,
                )
                session_service.append_transcript(
                    call_session.id,
                    speaker="ai",
                    message_text=greeting,
                    language=greet_language,
                )
                transcript_history.append({"speaker": "ai", "content": greeting})
                playback_task = asyncio.create_task(
                    send_bot_audio(greeting, greet_language, "greeting")
                )
                continue

            if ev.event_type == "mark":
                mark_name = ev.mark_name
                if active_mark_label is None or mark_name == active_mark_label:
                    bot_speaking = False
                    active_mark_label = None
                    playback_expected_end_ts = 0.0
                    echo_cooldown_until = 0.0
                    barge_in_frames = 0
                    if call_session is not None:
                        session_service.update_live_state(
                            call_session, ai_state="listening", audio_active=True
                        )
                continue

            if ev.event_type == "dtmf":
                digit = ev.dtmf_digit or ""
                if digit in DTMF_LANGUAGE_MAP and call_session is not None:
                    active_language = DTMF_LANGUAGE_MAP[digit]
                    language_locked_by_dtmf = True
                    await close_live_stt()
                    session_service.update_live_state(
                        call_session, language=active_language
                    )
                elif digit == "0":
                    escalation_status = "escalated"
                continue

            if ev.event_type == "media" and ev.media_payload_b64:
                pcm_chunk = decode_base64_pcm(ev.media_payload_b64)
                if not pcm_chunk:
                    continue

                analysis = analyze_pcm_speech_frame(
                    pcm_chunk,
                    sample_rate=sample_rate,
                    noise_floor_rms=noise_floor_rms,
                    speech_min_rms=SPEECH_RMS_THRESHOLD,
                    barge_in_min_rms=BARGE_IN_RMS_THRESHOLD,
                )
                cleaned_chunk = analysis["cleaned_pcm"]

                if _is_bot_audio_playing_or_echoing():
                    sending_active = (
                        (playback_task is not None and not playback_task.done())
                        or (active_turn_task is not None and not active_turn_task.done())
                    )
                    if (
                        not sending_active
                        and playback_expected_end_ts > 0.0
                        and time.monotonic() >= playback_expected_end_ts + ECHO_TAIL_GUARD_SECONDS
                    ):
                        bot_speaking = False
                        active_mark_label = None
                        playback_expected_end_ts = 0.0
                        barge_in_frames = 0
                        barge_in_accumulated_s = 0.0
                        barge_in_ring_pcm.clear()
                        bot_echo_peak_rms = 0.0
                    else:
                        # Measure speaker echo during initial echo guard so loud AI playback doesn't false-trigger;
                        # require sustained vocal-band speech above both ambient noise & speaker echo floor to barge in.
                        frame_dur_s = len(pcm_chunk) / max(1, sample_rate * 2)
                        echo_elapsed = time.monotonic() - bot_speech_started_at
                        if bot_speaking and echo_elapsed < BARGE_IN_ECHO_GUARD_SECONDS:
                            bot_echo_peak_rms = max(
                                bot_echo_peak_rms * 0.85,
                                analysis["voice_band_rms"],
                            )
                            barge_in_frames = 0
                            barge_in_accumulated_s = 0.0
                            barge_in_ring_pcm.clear()
                        elif (
                            bot_speaking
                            and echo_elapsed >= BARGE_IN_ECHO_GUARD_SECONDS
                            and analysis["is_barge_in"]
                            and analysis["voice_band_rms"] >= max(BARGE_IN_RMS_THRESHOLD, bot_echo_peak_rms * 1.35)
                        ):
                            barge_in_frames += 1
                            barge_in_accumulated_s += frame_dur_s
                            barge_in_ring_pcm.extend(cleaned_chunk)
                            if (
                                barge_in_frames >= BARGE_IN_REQUIRED_FRAMES
                                and barge_in_accumulated_s >= BARGE_IN_MIN_DURATION_SECONDS - 0.005
                            ):
                                interrupting_pcm = bytes(barge_in_ring_pcm)
                                await trigger_barge_in()
                                barge_in_frames = 0
                                barge_in_accumulated_s = 0.0
                                barge_in_ring_pcm.clear()
                                speech_active = True
                                silence_frames = 0
                                speech_buffer.extend(interrupting_pcm)
                                sess = await ensure_live_stt()
                                if sess is not None:
                                    await sess.send_audio(interrupting_pcm, sample_rate=sample_rate)
                        else:
                            barge_in_frames = 0
                            barge_in_accumulated_s = 0.0
                            barge_in_ring_pcm.clear()
                        continue

                # Update adaptive ambient noise floor smoothly during non-speech quiet frames
                if not analysis["is_speech"] and not speech_active:
                    noise_floor_rms = max(
                        35.0,
                        min(320.0, (0.9 * noise_floor_rms) + (0.1 * analysis["voice_band_rms"])),
                    )
                    # Keep brief ~200ms pre-roll ring buffer so consonant onsets aren't clipped
                    pre_roll_pcm.extend(cleaned_chunk)
                    max_preroll = int(sample_rate * 2 * 0.2)
                    if len(pre_roll_pcm) > max_preroll:
                        del pre_roll_pcm[: len(pre_roll_pcm) - max_preroll]
                    continue

                if analysis["is_speech"]:
                    if not speech_active:
                        speech_active = True
                        if pre_roll_pcm:
                            speech_buffer.extend(pre_roll_pcm)
                    silence_frames = 0
                    speech_buffer.extend(cleaned_chunk)
                    sess = await ensure_live_stt()
                    if sess is not None:
                        await sess.send_audio(cleaned_chunk, sample_rate=sample_rate)
                elif speech_active:
                    speech_buffer.extend(cleaned_chunk)
                    if live_stt_session is not None:
                        await live_stt_session.send_audio(cleaned_chunk, sample_rate=sample_rate)
                    silence_frames += 1
                    frame_duration_s = len(pcm_chunk) / max(1, sample_rate * 2)
                    if (
                        silence_frames * frame_duration_s >= SILENCE_FLUSH_SECONDS
                        or len(speech_buffer) >= MAX_UTTERANCE_BYTES
                    ):
                        utterance = bytes(speech_buffer)
                        speech_buffer.clear()
                        pre_roll_pcm.clear()
                        speech_active = False
                        silence_frames = 0
                        handed_stt = live_stt_session
                        live_stt_session = None

                        if active_turn_task and not active_turn_task.done():
                            active_turn_task.cancel()
                            try:
                                await active_turn_task
                            except (asyncio.CancelledError, Exception):
                                pass
                        active_turn_task = asyncio.create_task(
                            process_caller_utterance(utterance, handed_stt)
                        )
                continue

            if ev.event_type == "stop":
                if active_turn_task and not active_turn_task.done():
                    try:
                        await asyncio.wait_for(active_turn_task, timeout=4.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        active_turn_task.cancel()
                await finalize_call()
                break

    except WebSocketDisconnect:
        pass
    finally:
        if active_turn_task and not active_turn_task.done():
            active_turn_task.cancel()
            try:
                await active_turn_task
            except (asyncio.CancelledError, Exception):
                pass
        if playback_task and not playback_task.done():
            playback_task.cancel()
            try:
                await playback_task
            except (asyncio.CancelledError, Exception):
                pass

        # Flush any trailing un-transcribed speech before closing if substantial
        if speech_active and len(speech_buffer) > 0 and call_session is not None:
            try:
                handed_stt = live_stt_session
                live_stt_session = None
                await process_caller_utterance(bytes(speech_buffer), handed_stt)
            except Exception:
                pass

        await finalize_call()
        db.close()
