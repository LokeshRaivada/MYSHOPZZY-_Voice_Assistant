"""Application settings business service and live runtime status builder."""

from typing import Any, Dict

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
    "I am connecting you to a HEITS human specialist who can review your project details directly."
)

_LEGACY_AI_MODELS = {"gpt-4o-mini", "gpt-4o", "claude-3.5-sonnet", "llama-3.1-70b-local"}
_LEGACY_STT = {"deepgram-nova-2", "openai-whisper", "google-cloud-stt", "faster-whisper-local"}
_LEGACY_TTS = {"elevenlabs-flash", "openai-tts", "google-cloud-tts", "cartesia-sonic"}
_LEGACY_VOICES = {"aria-enterprise", "ravi-concierge", "nova-support", "ananya-regional"}


class SettingsService:
    """Manages persisted AI pipeline configuration in PostgreSQL."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = SettingsRepository(db)

    def _normalize_legacy_row(self, row: ApplicationSetting) -> ApplicationSetting:
        """Automatically repair legacy placeholder values from pre-local builds."""
        fixes: Dict[str, Any] = {}
        if (row.ai_model or "").strip().lower() in _LEGACY_AI_MODELS:
            fixes["ai_model"] = app_config.OLLAMA_MODEL or "qwen2.5:3b"
        if (row.stt_provider or "").strip().lower() in _LEGACY_STT:
            fixes["stt_provider"] = "faster-whisper"
        if (row.tts_provider or "").strip().lower() in _LEGACY_TTS:
            fixes["tts_provider"] = "piper"
        if (row.voice_profile or "").strip().lower() in _LEGACY_VOICES:
            fixes["voice_profile"] = app_config.PIPER_VOICE_EN or "en_US-lessac-medium"
        if not fixes:
            return row
        return self.repo.update(row, fixes)

    def get_or_create_default(self) -> ApplicationSetting:
        existing = self.repo.get_by_key("default")
        if existing is not None:
            return self._normalize_legacy_row(existing)
        default_row = ApplicationSetting(
            setting_key="default",
            ai_model=app_config.OLLAMA_MODEL or "qwen2.5:3b",
            stt_provider="faster-whisper",
            tts_provider=app_config.TTS_PROVIDER or "piper",
            voice_profile=app_config.PIPER_VOICE_EN or "en_US-lessac-medium",
            escalation_message=DEFAULT_ESCALATION_MESSAGE,
        )
        return self.repo.create(default_row)

    def update_default(self, payload: SettingsUpdate) -> ApplicationSetting:
        setting = self.get_or_create_default()
        updates = payload.model_dump(exclude_unset=True)
        if not updates:
            return setting
        return self.repo.update(setting, updates)

    async def get_runtime_status(self) -> Dict[str, Any]:
        """Inspect actual runtime readiness of Ollama, faster-whisper, Piper/Browser TTS, RAG, PostgreSQL, Memory, and Exotel."""
        from app.services.memory_service import session_memory
        from app.services.ollama_service import check_ollama_health
        from app.services.telephony.exotel_provider import exotel_provider
        from app.services.tts_service import get_tts_status
        from app.services.whisper_stt_service import get_whisper_status

        ollama_health = await check_ollama_health()
        whisper_status = get_whisper_status()
        tts_status = get_tts_status()
        db_status = check_database_connection()
        exotel_info = exotel_provider.get_status()

        docs_count = int(
            self.db.execute(select(func.count(KnowledgeDocument.id))).scalar() or 0
        )
        chunks_count = int(
            self.db.execute(select(func.count(DocumentChunk.id))).scalar() or 0
        )
        embedded_chunks_count = int(
            self.db.execute(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.embedding_json.is_not(None)
                )
            ).scalar()
            or 0
        )
        installed_models = ollama_health.get("installed_models", [])
        embed_model_name = app_config.OLLAMA_EMBEDDING_MODEL or "all-minilm"
        embed_model_ready = any(
            m.split(":")[0].lower() == embed_model_name.lower()
            for m in installed_models
        )

        llm_configured = (app_config.LLM_PROVIDER or "ollama").strip().lower()
        llm_connected = bool(
            ollama_health.get("reachable") and ollama_health.get("model_available")
        )
        llm_status_label = (
            "Connected"
            if llm_connected
            else "Model Missing"
            if ollama_health.get("reachable")
            else "Disconnected"
        )

        whisper_ready = bool(whisper_status.get("ready"))
        piper_ready = bool(tts_status.get("piper_ready"))
        redis_active = session_memory.backend_name == "redis"

        return {
            "status": "ok",
            "llm": {
                "configured_provider": llm_configured,
                "active_provider": "ollama" if llm_connected else "unavailable",
                "fallback_provider": None,
                "display_name": "Ollama (Local)",
                "model": ollama_health.get("model") or app_config.OLLAMA_MODEL,
                "installed_models": ollama_health.get("installed_models", []),
                "reachable": bool(ollama_health.get("reachable")),
                "model_available": bool(ollama_health.get("model_available")),
                "status": llm_status_label,
                "detail": ollama_health.get("detail", ""),
            },
            "stt": {
                "configured_provider": "faster-whisper",
                "active_provider": "faster-whisper" if whisper_ready else "unavailable",
                "fallback_provider": None,
                "model": whisper_status.get("model_size"),
                "device": str(whisper_status.get("device", "cpu")).upper(),
                "compute_type": whisper_status.get("compute_type"),
                "loaded": bool(whisper_status.get("loaded")),
                "cached": bool(whisper_status.get("cached")),
                "ready": whisper_ready,
                "status": "Ready" if whisper_ready else "Not Ready",
                "supported_languages": whisper_status.get("supported_languages", []),
            },
            "tts": {
                "configured_provider": tts_status.get("configured_provider"),
                "active_provider": tts_status.get("provider"),
                "primary_provider": "piper",
                "fallback_provider": "browser",
                "fallback_label": "Browser SpeechSynthesis",
                "piper_ready": piper_ready,
                "browser_ready": bool(tts_status.get("browser_speech_synthesis", True)),
                "status": "Ready" if piper_ready else "Fallback Active",
                "voices": tts_status.get("voices", []),
                "supported_languages": tts_status.get("supported_languages", []),
            },
            "rag": {
                "database": "PostgreSQL",
                "retrieval": (
                    "Hybrid Vector + BM25"
                    if embedded_chunks_count > 0
                    else "BM25"
                ),
                "storage": "document_chunks",
                "documents_count": docs_count,
                "chunks_count": chunks_count,
                "embedded_chunks_count": embedded_chunks_count,
                "embeddings_enabled": bool(embed_model_ready),
                "embedding_model": embed_model_name,
                "vector_similarity": bool(embedded_chunks_count > 0 and embed_model_ready),
                "ready": True,
                "status": "Ready",
            },
            "database": {
                "engine": "PostgreSQL 18",
                "connected": bool(db_status.get("connected")),
                "status": "Connected" if db_status.get("connected") else "Disconnected",
            },
            "memory": {
                "active_backend": session_memory.backend_name,
                "display_name": (
                    "Redis Session Store"
                    if redis_active
                    else "In-Memory TTL Cache (Local)"
                ),
                "redis_configured": bool(app_config.REDIS_URL),
                "redis_active": redis_active,
                "status": "Redis Active" if redis_active else "In-Memory Active (Redis Not Configured)",
            },
            "voice_transport": {
                "protocol": "WebSocket audio streaming",
                "path": "/ws/voice",
                "active": True,
                "status": "Ready",
            },
            "telephony": {
                "provider": "Exotel",
                "configured": bool(exotel_info.get("configured")),
                "active": bool(exotel_info.get("configured")),
                "missing_fields": exotel_info.get("missing_fields", []),
                "status": (
                    "Configured"
                    if exotel_info.get("configured")
                    else "Unavailable (Not Configured)"
                ),
            },
        }
