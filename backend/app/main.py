"""FastAPI application entrypoint for HEITS AI Voice Assistant (Phase 1)."""

from contextlib import asynccontextmanager
from typing import Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.api.routes.voice_ws import ws_router
from app.core.config import settings
from app.core.database import SessionLocal, init_db
from app.core.exceptions import register_exception_handlers
from app.services.auth_service import ensure_default_admin_exists
from app.websocket.call_ws import call_ws_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLAlchemy metadata and optional bootstrap admin during startup."""
    init_db()
    if SessionLocal is not None:
        try:
            with SessionLocal() as db:
                ensure_default_admin_exists(db)
        except Exception:
            pass
    yield


def create_application() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "FastAPI + PostgreSQL Backend for HEITS AI Voice Assistant. "
            "Provides SQLAlchemy 2.x ORM models, Alembic migrations, Customer and "
            "Conversation CRUD APIs, CORS for the React frontend, and health checks."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    allow_origin_regex = (
        r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
        if settings.APP_ENV == "development"
        else None
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_origin_regex=allow_origin_regex,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    register_exception_handlers(application)
    application.include_router(api_router, prefix=settings.API_V1_PREFIX)
    application.include_router(ws_router)
    application.include_router(call_ws_router)

    @application.get("/", tags=["Root"], summary="API Root")
    async def root() -> Dict[str, str]:
        return {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "docs": "/docs",
            "health": f"{settings.API_V1_PREFIX}/health",
        }

    return application


app = create_application()
