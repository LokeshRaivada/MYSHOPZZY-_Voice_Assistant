"""Application settings business service and live runtime status builder."""

import time
from types import SimpleNamespace
from typing import Any, Dict, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings as app_config
from app.core.database import check_database_connection
from app.models.application_setting import ApplicationSetting
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.repositories.settings_repository import SettingsRepository
from app.schemas.settings import SettingsUpdate

DEFAULT_ESCALATION_MESSAGE = (
    "Let me note your requirement and connect you with our MyShopzzy sales team so they can help you directly."
)

_LEGACY_AI_MODELS = {"gpt-4o-mini", "gpt-4o", "claude-3.5-sonnet", "llama-3.1-70b-local", "qwen2.5:3b"}
_LEGACY_STT = {"deepgram-nova-2", "openai-whisper", "google-cloud-stt", "faster-whisper-local", "faster-whisper"}
_LEGACY_TTS = {"elevenlabs-flash", "openai-tts", "google-cloud-tts", "cartesia-sonic", "piper"}
_LEGACY_VOICES = {
    "aria-enterprise",
    "ravi-concierge",
    "nova-support",
    "ananya-regional",
    "en_us-lessac-medium",
    "en_us-amy-medium",
    "te_in-padmavathi-medium",
    "hi_in-rohan-medium",
    "pooja_te_conversation",
}


_DEFAULT_SETTINGS_CACHE: Dict[str, Tuple[float, Any]] = {}
_DEFAULT_SETTINGS_TTL_SECONDS = 10.0


def invalidate_settings_cache() -> None:
    _DEFAULT_SETTINGS_CACHE.clear()


def _snapshot_setting(row: ApplicationSetting) -> SimpleNamespace:
    return SimpleNamespace(
        id=row.id,
        setting_key=row.setting_key,
        ai_model=row.ai_model,
        temperature=row.temperature,
        max_tokens=row.max_tokens,
        stt_provider=row.stt_provider,
        tts_provider=row.tts_provider,
        voice_profile=row.voice_profile,
        speech_pace=row.speech_pace,
        language=row.language,
        memory_enabled=row.memory_enabled,
        memory_window_turns=row.memory_window_turns,
        redis_session_ttl_mins=row.redis_session_ttl_mins,
        rag_top_k=row.rag_top_k,
        human_transfer_enabled=row.human_transfer_enabled,
        transfer_confidence_threshold=row.transfer_confidence_threshold,
        escalation_queue=row.escalation_queue,
        escalation_message=row.escalation_message,
    )


class SettingsService:
    """Manages persisted AI pipeline configuration in PostgreSQL."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = SettingsRepository(db)

    def _normalize_legacy_row(self, row: ApplicationSetting) -> ApplicationSetting:
        """Upgrade legacy placeholder/local rows cleanly to Sarvam + Gemini defaults."""
        fixes: Dict[str, Any] = {}
        if (row.ai_model or "").strip().lower() in _LEGACY_AI_MODELS:
            fixes["ai_model"] = app_config.GEMINI_MODEL or "gemini-2.5-flash"
        if (row.stt_provider or "").strip().lower() in _LEGACY_STT:
            fixes["stt_provider"] = "sarvam-saaras-v4"
        if (row.tts_provider or "").strip().lower() in _LEGACY_TTS:
            fixes["tts_provider"] = "sarvam-bulbul-v4-flash"
        if (row.voice_profile or "").strip().lower() in _LEGACY_VOICES:
            fixes["voice_profile"] = app_config.SARVAM_TTS_SPEAKER_TE or "kavitha_te_conversation"
        if "heits" in (row.escalation_queue or "").lower():
            fixes["escalation_queue"] = "MyShopzzy Sales & Onboarding Team"
        if not fixes:
            return row
        return self.repo.update(row, fixes)

    def _bind_key(self) -> str:
        try:
            b = self.db.get_bind()
            return f"{b.url}#{id(b)}"
        except Exception:
            return "default"

    def get_cached_default(self) -> Any:
        key = self._bind_key()
        now = time.monotonic()
        cached = _DEFAULT_SETTINGS_CACHE.get(key)
        if cached is not None and (now - cached[0]) <= _DEFAULT_SETTINGS_TTL_SECONDS:
            return cached[1]
        row = self.get_or_create_default()
        snap = _snapshot_setting(row)
        if len(_DEFAULT_SETTINGS_CACHE) > 24:
            _DEFAULT_SETTINGS_CACHE.clear()
        _DEFAULT_SETTINGS_CACHE[key] = (now, snap)
        return snap

    def get_or_create_default(self) -> ApplicationSetting:
        existing = self.repo.get_by_key("default")
        if existing is not None:
            return self._normalize_legacy_row(existing)
        default_row = ApplicationSetting(
            setting_key="default",
            ai_model=app_config.GEMINI_MODEL or "gemini-2.5-flash",
            stt_provider="sarvam-saaras-v4",
            tts_provider="sarvam-bulbul-v4-flash",
            voice_profile=app_config.SARVAM_TTS_SPEAKER_TE or "kavitha_te_conversation",
            speech_pace=float(getattr(app_config, "SARVAM_TTS_PACE", 1.0)),
            escalation_message=DEFAULT_ESCALATION_MESSAGE,
        )
        created = self.repo.create(default_row)
        invalidate_settings_cache()
        return created

    def update_default(self, payload: SettingsUpdate) -> ApplicationSetting:
        setting = self.get_or_create_default()
        updates = payload.model_dump(exclude_unset=True)
        if not updates:
            return setting
        updated = self.repo.update(setting, updates)
        invalidate_settings_cache()
        return updated

    async def get_runtime_status(self) -> Dict[str, Any]:
        """Inspect live readiness of Gemini 2.5 Flash, Sarvam STT/TTS, Qdrant, PostgreSQL, Memory, and Exotel."""
        from app.services.gemini_service import check_gemini_health
        from app.services.memory_service import session_memory
        from app.services.qdrant_service import check_qdrant_health
        from app.services.sarvam_stt_service import get_sarvam_stt_status
        from app.services.sarvam_tts_service import get_sarvam_tts_status
        from app.services.telephony.exotel_provider import exotel_provider

        current_settings = self.get_or_create_default()
        gemini_health = await check_gemini_health()
        stt_status = get_sarvam_stt_status()
        tts_status = get_sarvam_tts_status(db=self.db)
        qdrant_health = await check_qdrant_health()
        db_status = check_database_connection()
        exotel_info = exotel_provider.get_status()

        docs_count = int(
            self.db.execute(select(func.count(KnowledgeDocument.id))).scalar() or 0
        )
        chunks_count = int(
            self.db.execute(select(func.count(DocumentChunk.id))).scalar() or 0
        )
        qdrant_vectors = int(qdrant_health.get("points_count") or 0)
        redis_active = session_memory.backend_name == "redis"

        return {
            "status": "ok",
            "llm": {
                "configured_provider": "gemini",
                "active_provider": "gemini" if gemini_health["configured"] else "unavailable",
                "display_name": "Google Gemini API",
                "model": app_config.GEMINI_MODEL or "gemini-2.5-flash",
                "installed_models": [app_config.GEMINI_MODEL or "gemini-2.5-flash"],
                "reachable": bool(gemini_health["reachable"]),
                "model_available": bool(gemini_health["configured"]),
                "status": "Connected" if gemini_health["configured"] else "Missing GEMINI_API_KEY",
            },
            "stt": {
                "configured_provider": "sarvam",
                "active_provider": "sarvam" if stt_status["ready"] else "unavailable",
                "model": app_config.SARVAM_STT_MODEL,
                "mode": app_config.SARVAM_STT_MODE,
                "keyterm_prompting": True,
                "realtime_streaming": True,
                "ready": bool(stt_status["ready"]),
                "status": stt_status["status"],
                "supported_languages": stt_status["supported_languages"],
            },
            "tts": {
                "configured_provider": "sarvam",
                "active_provider": "sarvam" if tts_status["ready"] else "browser",
                "primary_provider": "sarvam",
                "model": app_config.SARVAM_TTS_MODEL,
                "speech_pace": float(getattr(current_settings, "speech_pace", 1.2)),
                "fallback_provider": "browser",
                "fallback_label": "Browser SpeechSynthesis",
                "sarvam_ready": bool(tts_status["ready"]),
                "browser_ready": True,
                "status": "Ready" if tts_status["ready"] else "Missing SARVAM_API_KEY (Browser Fallback)",
                "voices": tts_status["voices"],
                "supported_languages": tts_status["supported_languages"],
            },
            "rag": {
                "database": "PostgreSQL + Qdrant",
                "vector_db": "Qdrant",
                "qdrant_mode": qdrant_health.get("mode"),
                "qdrant_connected": bool(qdrant_health.get("connected")),
                "collection_name": qdrant_health.get("collection_name"),
                "retrieval": "Qdrant Vector + Hybrid Lexical",
                "documents_count": docs_count,
                "chunks_count": chunks_count,
                "embedded_chunks_count": qdrant_vectors,
                "embeddings_enabled": bool(gemini_health["configured"] and qdrant_health.get("connected")),
                "embedding_model": app_config.GEMINI_EMBEDDING_MODEL or "gemini-embedding-2",
                "embedding_dimensions": app_config.GEMINI_EMBEDDING_DIMENSIONS,
                "vector_similarity": bool(qdrant_vectors > 0 and gemini_health["configured"]),
                "ready": bool(qdrant_health.get("connected")),
                "status": qdrant_health.get("status", "Ready"),
            },
            "database": {
                "engine": "PostgreSQL",
                "connected": bool(db_status.get("connected")),
                "status": "Connected" if db_status.get("connected") else "Disconnected",
            },
            "memory": {
                "active_backend": session_memory.backend_name,
                "display_name": "Redis Session Store" if redis_active else "In-Memory TTL Cache",
                "redis_configured": bool(app_config.REDIS_URL),
                "redis_active": redis_active,
                "status": "Redis Active" if redis_active else "In-Memory Active",
            },
            "voice_transport": {
                "protocol": "WebSocket streaming",
                "path": "/ws/voice",
                "active": True,
                "status": "Ready",
            },
            "telephony": {
                "provider": "Exotel",
                "configured": bool(exotel_info.get("configured")),
                "active": bool(exotel_info.get("configured")),
                "missing_fields": exotel_info.get("missing_fields", []),
                "status": "Configured" if exotel_info.get("configured") else "Unavailable (Not Configured)",
            },
        }
