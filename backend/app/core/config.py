"""Application settings loaded from environment variables via python-dotenv & Pydantic."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, List, Optional

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Load backend/.env if present without overwriting existing OS environment variables
BACKEND_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_ROOT / ".env", override=False)


class Settings(BaseSettings):
    """Centralized configuration for HEITS AI Voice Assistant FastAPI backend."""

    APP_NAME: str = "HEITS AI Voice Assistant API"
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
    DEFAULT_ADMIN_NAME: str = "HEITS Admin"

    # Local Free AI Configuration (Ollama)
    LLM_PROVIDER: str = "ollama"
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "qwen2.5:3b"
    OLLAMA_TIMEOUT_SECONDS: float = 90.0
    OLLAMA_KEEP_ALIVE: str = "10m"
    EMBEDDING_PROVIDER: str = "ollama"
    OLLAMA_EMBEDDING_MODEL: str = "all-minilm"
    EMBEDDING_TIMEOUT_SECONDS: float = 35.0

    # Local Speech-to-Text (faster-whisper)
    WHISPER_MODEL_SIZE: str = "small"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    WHISPER_MAX_AUDIO_BYTES: int = 10 * 1024 * 1024
    WHISPER_MAX_DURATION_SECONDS: float = 60.0
    WHISPER_MIN_DURATION_SECONDS: float = 0.35

    # Local Text-to-Speech (Piper local neural TTS default; browser SpeechSynthesis fallback)
    TTS_PROVIDER: str = "piper"
    PIPER_EXECUTABLE_PATH: Optional[str] = None
    PIPER_VOICE_MODELS_DIR: Optional[str] = str(BACKEND_ROOT / "models" / "piper")
    PIPER_USE_CUDA: bool = False
    PIPER_SYNTHESIS_TIMEOUT_SECONDS: float = 30.0
    PIPER_VOICE_EN: Optional[str] = "en_US-lessac-medium"
    PIPER_VOICE_TE: Optional[str] = "te_IN-padmavathi-medium"
    PIPER_VOICE_HI: Optional[str] = "hi_IN-rohan-medium"

    # Optional Phase 5 Integrations (Redis Memory & External LLM Providers)
    REDIS_URL: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    DEEPGRAM_API_KEY: Optional[str] = None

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


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
