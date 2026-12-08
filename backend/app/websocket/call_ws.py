"""Exotel AgentStream bidirectional media WebSocket endpoint (/ws/exotel/media)."""

import asyncio
import json
import logging
from typing import Dict, List, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.models.call_session import CallSession
from app.services.call_orchestrator import (
    GREETING_TEXTS,
    build_post_call_summary,
    generate_telephone_reply,
    synthesize_exotel_chunks,
)
from app.services.settings_service import SettingsService
from app.services.telephony.base_provider import TelephonyAuthError
from app.services.telephony.call_audio_service import (
    decode_base64_pcm,
    pcm_rms_energy,
)
from app.services.telephony.call_session_service import CallSessionService
from app.services.telephony.exotel_provider import exotel_provider
from app.services.telephony.stt_service import SpeechToTextError, transcribe_telephone_pcm

logger = logging.getLogger("heits.telephony.ws")
call_ws_router = APIRouter(tags=["Exotel Media WebSocket"])

SPEECH_RMS_THRESHOLD = 260.0
BARGE_IN_RMS_THRESHOLD = 950.0
SILENCE_FLUSH_SECONDS = 0.65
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
    active_language = "English"
    escalation_status = "none"

    speech_buffer = bytearray()
    speech_active = False
    silence_frames = 0
    barge_in_frames = 0
    bot_speaking = False
    playback_task: Optional[asyncio.Task] = None
    transcript_history: List[Dict[str, str]] = []
    turn_counter = 0
    completed_persisted = False

    async def finalize_call() -> None:
        nonlocal completed_persisted
        if completed_persisted or call_session is None:
            return
        completed_persisted = True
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

    async def send_bot_audio(text: str, lang: str, mark_label: str) -> None:
        nonlocal bot_speaking
        if not stream_sid:
            return
        bot_speaking = True
        if call_session is not None:
            session_service.update_live_state(
                call_session, ai_state="speaking", audio_active=True, language=lang
            )
        try:
            chunks_b64 = await synthesize_exotel_chunks(
                text, language=lang, target_sample_rate=sample_rate
            )
            for chunk_b64 in chunks_b64:
                if not bot_speaking:
                    break
                await websocket.send_json(
                    exotel_provider.build_media_message(stream_sid, chunk_b64)
                )
                await asyncio.sleep(0.02)

            if bot_speaking:
                await websocket.send_json(
                    exotel_provider.build_mark_message(stream_sid, mark_label)
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Exotel TTS playback error (%s)", exc.__class__.__name__)
        finally:
            bot_speaking = False
            if call_session is not None:
                session_service.update_live_state(
                    call_session, ai_state="listening", audio_active=True
                )

    async def trigger_barge_in() -> None:
        nonlocal bot_speaking, playback_task
        if playback_task and not playback_task.done():
            playback_task.cancel()
            try:
                await playback_task
            except asyncio.CancelledError:
                pass
        bot_speaking = False
        if stream_sid:
            await websocket.send_json(exotel_provider.build_clear_message(stream_sid))

    async def process_caller_utterance(pcm_bytes: bytes) -> None:
        nonlocal active_language, escalation_status, playback_task, turn_counter
        if call_session is None or not pcm_bytes:
            return

        session_service.update_live_state(
            call_session, ai_state="processing", audio_active=False
        )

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

        if not transcript:
            session_service.update_live_state(
                call_session, ai_state="listening", audio_active=True
            )
            return

        session_service.append_transcript(
            call_session.id,
            speaker="customer",
            message_text=transcript,
            language=active_language,
        )
        transcript_history.append({"speaker": "customer", "content": transcript})

        try:
            reply = await generate_telephone_reply(
                db,
                caller_text=transcript,
                history=[
                    {
                        "role": "customer" if h["speaker"] == "customer" else "ai",
                        "content": h["content"],
                    }
                    for h in transcript_history[:-1]
                ],
                language=active_language,
            )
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

    try:
        app_settings = SettingsService(db).get_or_create_default()
        active_language = app_settings.language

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
                active_language = call_session.selected_language

                greeting = GREETING_TEXTS.get(active_language, GREETING_TEXTS["English"])
                session_service.append_transcript(
                    call_session.id,
                    speaker="ai",
                    message_text=greeting,
                    language=active_language,
                )
                transcript_history.append({"speaker": "ai", "content": greeting})
                playback_task = asyncio.create_task(
                    send_bot_audio(greeting, active_language, "greeting")
                )
                continue

            if ev.event_type == "mark":
                bot_speaking = False
                continue

            if ev.event_type == "dtmf":
                digit = ev.dtmf_digit or ""
                if digit in DTMF_LANGUAGE_MAP and call_session is not None:
                    active_language = DTMF_LANGUAGE_MAP[digit]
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

                rms = pcm_rms_energy(pcm_chunk)

                # Handle barge-in if caller speaks loudly over bot playback
                if bot_speaking:
                    if rms >= BARGE_IN_RMS_THRESHOLD:
                        barge_in_frames += 1
                        if barge_in_frames >= 3:
                            await trigger_barge_in()
                            barge_in_frames = 0
                            speech_active = True
                            speech_buffer.extend(pcm_chunk)
                    else:
                        barge_in_frames = 0
                    continue

                if rms >= SPEECH_RMS_THRESHOLD:
                    speech_active = True
                    silence_frames = 0
                    speech_buffer.extend(pcm_chunk)
                elif speech_active:
                    speech_buffer.extend(pcm_chunk)
                    silence_frames += 1
                    frame_duration_s = len(pcm_chunk) / max(1, sample_rate * 2)
                    if (
                        silence_frames * frame_duration_s >= SILENCE_FLUSH_SECONDS
                        or len(speech_buffer) >= MAX_UTTERANCE_BYTES
                    ):
                        utterance = bytes(speech_buffer)
                        speech_buffer.clear()
                        speech_active = False
                        silence_frames = 0
                        await process_caller_utterance(utterance)
                continue

            if ev.event_type == "stop":
                await finalize_call()
                break

    except WebSocketDisconnect:
        pass
    finally:
        if playback_task and not playback_task.done():
            playback_task.cancel()
            try:
                await playback_task
            except asyncio.CancelledError:
                pass

        # Flush any trailing un-transcribed speech before closing if substantial
        if speech_active and len(speech_buffer) > 0 and call_session is not None:
            try:
                await process_caller_utterance(bytes(speech_buffer))
            except Exception:
                pass

        await finalize_call()
        db.close()
