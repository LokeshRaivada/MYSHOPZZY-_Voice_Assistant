"""Application settings loaded from environment variables via python-dotenv & Pydantic."""

from functools import lru_cache
import os
from pathlib import Path
from typing import Annotated, Dict, List, Optional

from dotenv import dotenv_values, load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Load backend/.env if present without overwriting existing OS environment variables
BACKEND_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_ROOT / ".env", override=False)


class Settings(BaseSettings):
    """Centralized configuration for HEITS AI Voice Assistant FastAPI backend."""

    APP_NAME: str = "MyShopzzy AI Sales Agent API"
    APP_VERSION: str = "0.2.0"
    APP_ENV: str = "development"
    DEBUG: bool = True

    API_V1_PREFIX: str = "/api/v1"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Comma-separated or JSON list of allowed frontend origins
    CORS_ORIGINS: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            "http://localhost:5175",
            "http://127.0.0.1:5175",
        ]
    )

    # PostgreSQL & SQLAlchemy Configuration (loaded from env; never hardcoded)
    DATABASE_URL: Optional[str] = None
    DB_ECHO: bool = False
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10

    # Security & JWT Authentication
    SECRET_KEY: Optional[str] = None
    JWT_SECRET_KEY: Optional[str] = None
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    AUTH_AUDIT_LOG_ENABLED: bool = True
    DEFAULT_ADMIN_EMAIL: Optional[str] = None
    DEFAULT_ADMIN_PASSWORD: Optional[str] = None
    DEFAULT_ADMIN_NAME: str = "MyShopzzy Admin"

    # Modernized Voice & AI Stack: Sarvam AI (STT/TTS) + Google Gemini (LLM/Embeddings) + Qdrant
    AGENT_NAME: str = "Kavitha"
    SARVAM_API_KEY: Optional[str] = None
    SARVAM_BASE_URL: str = "https://api.sarvam.ai"
    SARVAM_STT_MODEL: str = "saaras:v4"
    SARVAM_STT_MODE: str = "codemix"
    SARVAM_TTS_MODEL: str = "bulbul:v4-flash"
    SARVAM_TTS_SPEAKER_EN: str = "ishita_enhi_customer"
    SARVAM_TTS_SPEAKER_TE: str = "kavitha_te_conversation"
    SARVAM_TTS_SPEAKER_HI: str = "kavya_hi_conversational"
    SARVAM_TTS_PACE: float = 1.0
    TELEPHONY_TTS_SPEAKER_EN: str = "ishita_enhi_customer"
    TELEPHONY_TTS_SPEAKER_TE: str = "kavitha_te_conversation"
    TELEPHONY_TTS_SPEAKER_HI: str = "kavya_hi_conversational"
    TELEPHONY_TTS_PACE: float = 1.0
    TELEPHONY_TTS_TEMPERATURE: float = 0.75
    TELEPHONY_TTS_PITCH: float = 0.0
    TELEPHONY_USE_CLONED_VOICE: bool = False
    ENABLE_VOICE_BACKCHANNELS: bool = True
    VOICE_BACKCHANNEL_MIN_SPEECH_MS: int = 4000
    VOICE_BARGE_DEBUG: bool = False
    AMBIENCE_ENABLED: bool = True
    AMBIENCE_VOLUME_DB: float = -20.0
    CARTESIA_API_KEY: Optional[str] = None
    CARTESIA_MODEL: str = "sonic-3.6"
    CARTESIA_VOICE_ID: str = "f786b574-daa5-4673-aa0c-cbe3e8534c02"
    CARTESIA_LANGUAGE: str = "te"
    CARTESIA_SPEED: float = 0.8
    CARTESIA_API_VERSION: str = "2025-04-16"
    CARTESIA_STALL_TIMEOUT_SECONDS: float = 1.5
    CARTESIA_TIMEOUT_SECONDS: float = 12.0
    SARVAM_TIMEOUT_SECONDS: float = 20.0
    SARVAM_MAX_AUDIO_BYTES: int = 10 * 1024 * 1024
    SARVAM_MAX_DURATION_SECONDS: float = 60.0
    SARVAM_MIN_DURATION_SECONDS: float = 0.35

    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    FALLBACK_GEMINI_MODEL: str = "gemini-3.1-flash-lite"
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-2"
    GEMINI_EMBEDDING_DIMENSIONS: int = 1536
    GEMINI_TIMEOUT_SECONDS: float = 25.0
    GEMINI_MAX_RETRIES: int = 2
    GEMINI_VOICE_THINKING_BUDGET: int = 0

    QDRANT_URL: str = "http://127.0.0.1:6333"
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION_NAME: str = "heits_knowledge_chunks"
    QDRANT_LOCAL_PATH: str = str(BACKEND_ROOT / "qdrant_storage")
    QDRANT_TIMEOUT_SECONDS: float = 10.0
    RAG_TOP_K: int = 4
    RAG_MIN_SCORE: float = 0.35

    # Active primary runtime labels
    LLM_PROVIDER: str = "gemini"
    TTS_PROVIDER: str = "sarvam"
    STT_PROVIDER: str = "sarvam"
    EMBEDDING_PROVIDER: str = "gemini"
    REDIS_URL: Optional[str] = None
    BUSINESS_COUNT: str = "20–30"
    BUSINESS_CATEGORIES_WITH_COUNT: str = ""
    DEMO_HOURS: str = "10:00–19:00"
    DEMO_START_HOUR: int = 10
    DEMO_END_HOUR: int = 19
    DEMO_ALLOWED_DAYS: str = "Monday-Saturday"
    DEMO_TIMEZONE: str = "Asia/Kolkata"

    # Exotel Telephony Configuration (Incoming Calls & Bidirectional Voicebot Streaming)
    EXOTEL_ACCOUNT_SID: Optional[str] = None
    EXOTEL_API_KEY: Optional[str] = None
    EXOTEL_API_TOKEN: Optional[str] = None
    EXOTEL_SUBDOMAIN: str = "api.exotel.com"
    EXOTEL_VIRTUAL_NUMBER: Optional[str] = None
    EXOTEL_PUBLIC_BASE_URL: Optional[str] = None
    EXOTEL_WEBHOOK_TOKEN: Optional[str] = None
    EXOTEL_SAMPLE_RATE: int = 8000

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value):
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    def validate_runtime_configuration(self) -> Dict[str, List[str]]:
        """Validate required configuration at startup without logging or returning secrets."""
        missing: List[str] = []
        warnings: List[str] = []

        if not self.DATABASE_URL:
            missing.append("DATABASE_URL")
        if not self.SECRET_KEY or "replace-with" in self.SECRET_KEY:
            warnings.append("SECRET_KEY is missing or using a placeholder")
        if not self.JWT_SECRET_KEY or "replace-with" in self.JWT_SECRET_KEY:
            warnings.append("JWT_SECRET_KEY is missing or using a placeholder")
        if not self.SARVAM_API_KEY:
            warnings.append("SARVAM_API_KEY is not configured")
        if not self.GEMINI_API_KEY:
            warnings.append("GEMINI_API_KEY is not configured")
        if not self.QDRANT_URL and not self.QDRANT_LOCAL_PATH:
            missing.append("QDRANT_URL")

        return {"missing": missing, "warnings": warnings}


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()


def refresh_sarvam_api_key_from_env(current_key: Optional[str] = None) -> Optional[str]:
    """Re-read SARVAM_API_KEY from backend/.env outside pytest so rotated keys take effect without restart."""
    if os.getenv("PYTEST_CURRENT_TEST") is not None:
        return None
    env_path = BACKEND_ROOT / ".env"
    if not env_path.is_file():
        return None
    try:
        vals = dotenv_values(env_path)
    except Exception:
        return None
    fresh = (vals.get("SARVAM_API_KEY") or "").strip()
    existing = (current_key if current_key is not None else settings.SARVAM_API_KEY or "").strip()
    if fresh and fresh != existing:
        os.environ["SARVAM_API_KEY"] = fresh
        settings.SARVAM_API_KEY = fresh
        return fresh
    return None
