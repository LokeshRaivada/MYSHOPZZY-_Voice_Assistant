"""FastAPI application entrypoint for HEITS AI Voice Assistant (Phase 1)."""

from contextlib import asynccontextmanager
import asyncio
import logging
import os
from typing import Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.api.routes.voice_ws import ws_router
from app.core.config import settings
from app.core.database import SessionLocal, init_db
from app.core.exceptions import register_exception_handlers
from app.services.auth_service import ensure_default_admin_exists
from app.services.qdrant_service import warmup_qdrant
from app.websocket.call_ws import call_ws_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Validate configuration, initialize SQLAlchemy metadata, and bootstrap default admin."""
    logger = logging.getLogger("heits.startup")
    cfg_check = settings.validate_runtime_configuration()
    for key_name in cfg_check["missing"]:
        logger.error("Missing required startup configuration: %s", key_name)
    for warn_msg in cfg_check["warnings"]:
        logger.warning("Startup configuration notice: %s", warn_msg)

    init_db()
    if SessionLocal is not None:
        try:
            with SessionLocal() as db:
                ensure_default_admin_exists(db)
        except Exception:
            pass
    await warmup_qdrant()
    if os.getenv("PYTEST_CURRENT_TEST") is None and (settings.SARVAM_API_KEY or "").strip():
        try:
            from app.services.gemini_service import warm_gemini_llm_and_embeddings
            from app.services.sarvam_tts_service import (
                clear_pregenerated_greeting_cache,
                get_backchannel_pool_texts,
                get_filler_pool_texts,
                get_or_pregenerate_greeting_wav_chunks,
                get_or_synth_filler_wav_chunks,
                get_reaction_pool_texts,
            )
            from app.services.voice_orchestrator import build_initial_greeting

            clear_pregenerated_greeting_cache()
            default_tenglish_greet = build_initial_greeting(language="Telugu", call_direction="inbound")
            warm_clips = [
                (default_tenglish_greet, "Telugu"),
                (build_initial_greeting(language="Telugu", call_direction="inbound", honorific="madam"), "Telugu"),
                (build_initial_greeting(language="English", call_direction="inbound"), "English"),
                (build_initial_greeting(language="Hindi", call_direction="inbound"), "Hindi"),
                ("ఇప్పుడు ఒక two minutes మాట్లాడొచ్చా sir, free గా ఉన్నారా?", "Telugu"),
                ("ఇప్పుడు ఒక two minutes మాట్లాడొచ్చా madam, free గా ఉన్నారా?", "Telugu"),
                ("Can we talk for two minutes right now, sir, are you free?", "English"),
                ("పర్లేదు sir, మేము shops కి సొంత online store చేసి ఇస్తాం. ఒక two minutes మాట్లాడొచ్చా?", "Telugu"),
                ("థాంక్యూ. ఇంతకీ మీరు ఏ business చేస్తున్నారు?", "Telugu"),
                ("Thank you. What kind of business do you run?", "English"),
                ("పర్లేదు, ఎప్పుడు free గా ఉంటారు? అప్పుడే call చేస్తా.", "Telugu"),
                ("మీకు ఇప్పటికే ఏమైనా website ఉందా?", "Telugu"),
                ("ఏ platform లో ఉంది? Orders బాగా వస్తున్నాయా?", "Telugu"),
                ("మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు, Instagram లోనా, WhatsApp లోనా?", "Telugu"),
                ("మీరు ఏ time కి free గా ఉంటారు? అప్పుడు నేనే call చేసి demo చూపిస్తా.", "Telugu"),
                ("Pro plan సంవత్సరానికి one thousand nine hundred ninety-nine rupees, అంటే నెలకి దాదాపు one sixty-seven మాత్రమే.", "Telugu"),
                ("మీ పేరు ఏంటి sir?", "Telugu"),
            ]
            # Deduplicated Telugu, English & Hindi reaction, filler, and backchannel clips on active Pooja voice
            _warm_seen = set()
            filler_warm_specs = []
            for _txt, _lg in (
                [(txt, "Telugu") for txt in get_filler_pool_texts(language="Telugu", honorific="sir")]
                + [(txt, "Telugu") for txt in get_reaction_pool_texts(language="Telugu", honorific="sir")]
                + [(txt, "Telugu") for txt in get_backchannel_pool_texts(language="Telugu")]
                + [(txt, "English") for txt in get_filler_pool_texts(language="English", honorific="sir")]
                + [(txt, "English") for txt in get_reaction_pool_texts(language="English", honorific="sir")]
                + [(txt, "English") for txt in get_backchannel_pool_texts(language="English")]
                + [(txt, "Hindi") for txt in get_filler_pool_texts(language="Hindi", honorific="sir")]
                + [(txt, "Hindi") for txt in get_reaction_pool_texts(language="Hindi", honorific="sir")]
                + [(txt, "Hindi") for txt in get_backchannel_pool_texts(language="Hindi")]
                + [("Yes, sir.", "English"), ("Right, sir.", "English"), ("Got it, sir.", "English")]
            ):
                if (_txt, _lg) not in _warm_seen:
                    _warm_seen.add((_txt, _lg))
                    filler_warm_specs.append((_txt, _lg))

            async def _warm_greets():
                from app.services.sarvam_tts_service import (
                    _PREGENERATED_GREETING_CACHE,
                    _synth_wav_chunks_cached,
                    get_unified_voice_config,
                )

                sem = asyncio.Semaphore(4)

                async def _warm_clip(clip_text: str, clip_lang: str):
                    async with sem:
                        return await get_or_pregenerate_greeting_wav_chunks(
                            clip_text,
                            language=clip_lang,
                            voice_id=settings.SARVAM_TTS_SPEAKER_TE,
                        )

                async def _warm_filler(f_text: str, f_lang: str):
                    async with sem:
                        return await _synth_wav_chunks_cached(
                            f_text,
                            validated=f_lang,
                            cfg=get_unified_voice_config(
                                language=f_lang,
                                voice_id=settings.SARVAM_TTS_SPEAKER_TE,
                                sample_rate=22050,
                            ),
                            use_ws_stream=False,
                        )

                await asyncio.gather(
                    *(_warm_clip(clip_text, clip_lang) for clip_text, clip_lang in warm_clips),
                    *(_warm_filler(f_text, f_lang) for f_text, f_lang in filler_warm_specs),
                    warm_gemini_llm_and_embeddings(),
                    return_exceptions=True,
                )
                logging.getLogger("myshopzzy.startup").info(
                    "WARM_CACHE_COMPLETE entries=%d", len(_PREGENERATED_GREETING_CACHE)
                )

            try:
                await asyncio.wait_for(_warm_greets(), timeout=25.0)
            except Exception:
                pass
        except Exception:
            pass
    yield


def create_application() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    elif root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "FastAPI + PostgreSQL Backend for MyShopzzy AI Sales Calling Agent. "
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
