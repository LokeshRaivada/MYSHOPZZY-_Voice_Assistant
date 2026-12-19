"""FastAPI application entrypoint for HEITS AI Voice Assistant (Phase 1)."""

from contextlib import asynccontextmanager
import asyncio
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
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


def _configure_file_logging() -> None:
    """Attach a rotating UTF-8 file logger at backend/logs/backend.log once per process."""
    try:
        log_dir = Path(__file__).resolve().parents[1] / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = (log_dir / "backend.log").resolve()
        root = logging.getLogger()
        for existing in root.handlers:
            if isinstance(existing, RotatingFileHandler) and Path(getattr(existing, "baseFilename", "")).resolve() == log_path:
                return
        handler = RotatingFileHandler(
            str(log_path),
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(handler)
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Validate configuration, initialize SQLAlchemy metadata, and bootstrap default admin."""
    _configure_file_logging()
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
    if os.getenv("PYTEST_CURRENT_TEST") is None:
        try:
            from app.services.gemini_service import warm_gemini_llm_and_embeddings
            from app.services.cartesia_tts_service import (
                get_cartesia_tts_status,
                pregenerate_cartesia_voice_cache,
            )

            active_provider = (settings.TTS_PROVIDER or "sarvam").strip().lower()
            if active_provider == "cartesia" and get_cartesia_tts_status()["ready"]:
                async def _warm_cartesia_and_llm():
                    warm_summary, _ = await asyncio.gather(
                        pregenerate_cartesia_voice_cache(
                            voice_id=settings.CARTESIA_VOICE_ID,
                            model=settings.CARTESIA_MODEL,
                            force_regenerate=False,
                        ),
                        warm_gemini_llm_and_embeddings(),
                        return_exceptions=True,
                    )
                    if isinstance(warm_summary, dict):
                        logging.getLogger("myshopzzy.startup").info(
                            "CARTESIA_WARM_CACHE voice=%s hits=%s new=%s chars=%s",
                            warm_summary.get("voice_id"),
                            warm_summary.get("cache_hit_count"),
                            warm_summary.get("synthesized_count"),
                            warm_summary.get("chars_synthesized"),
                        )

                try:
                    await asyncio.wait_for(_warm_cartesia_and_llm(), timeout=25.0)
                except Exception:
                    pass
            elif (settings.SARVAM_API_KEY or "").strip():
                from app.services.sarvam_tts_service import (
                    clear_pregenerated_greeting_cache,
                    get_backchannel_pool_texts,
                    get_filler_pool_texts,
                    get_or_pregenerate_greeting_wav_chunks,
                    get_reaction_pool_texts,
                )
                from app.services.voice_orchestrator import (
                    NO_WEBSITE_PITCH_VARIANTS_TE,
                    build_initial_greeting,
                )

                clear_pregenerated_greeting_cache()
                default_tenglish_greet = build_initial_greeting(language="Telugu", call_direction="inbound")
                warm_clips = [
                    (default_tenglish_greet, "Telugu"),
                    (build_initial_greeting(language="Telugu", call_direction="inbound", honorific="madam"), "Telugu"),
                    (build_initial_greeting(language="English", call_direction="inbound"), "English"),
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
                    ("Pro లోనే online store, shop billing, delivery ఇంకా coupons అన్నీ వస్తాయి sir. Advance లో extra గా వేరే దేశాల నుంచి orders, offer notifications ఉంటాయి, India లో sell చేస్తే Pro సరిపోతుంది.", "Telugu"),
                    ("Pro లోనే online store, shop billing, delivery ఇంకా coupons అన్నీ వస్తాయి madam. Advance లో extra గా వేరే దేశాల నుంచి orders, offer notifications ఉంటాయి, India లో sell చేస్తే Pro సరిపోతుంది.", "Telugu"),
                    ("Simple గా చెప్పాలంటే sir, India లో sell చేస్తే Pro చాలు. వేరే దేశాలకి కూడా అమ్మాలంటే Advance.", "Telugu"),
                    ("Sir, Pro covers online store, shop billing, delivery, and coupons. Advance adds international orders and offer notifications, so Pro is enough in India, sir.", "English"),
                    ("మీ పేరు ఏంటి sir?", "Telugu"),
                    ("ఒక్క నిమిషం sir…", "Telugu"),
                    ("ఒక్క నిమిషం madam…", "Telugu"),
                    ("One moment sir…", "English"),
                    ("Sorry sir, ఒకసారి మళ్ళీ చెప్తారా?", "Telugu"),
                    ("Sorry madam, ఒకసారి మళ్ళీ చెప్తారా?", "Telugu"),
                    ("Sorry అండి, ఒకసారి మళ్ళీ చెప్తారా?", "Telugu"),
                    ("Sorry sir, could you please repeat that once?", "English"),
                    ("Sorry sir, network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా.", "Telugu"),
                    ("Sorry madam, network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా.", "Telugu"),
                    ("Sorry అండి, network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా.", "Telugu"),
                    ("Sorry sir, the network is a bit slow right now. I will call you back in a minute.", "English"),
                    *((variant_text, "Telugu") for variant_text in NO_WEBSITE_PITCH_VARIANTS_TE),
                ]
                _warm_seen = set()
                filler_warm_specs = []
                for _txt, _lg in (
                    [(txt, "Telugu") for txt in get_filler_pool_texts(language="Telugu", honorific="sir")]
                    + [(txt, "Telugu") for txt in get_reaction_pool_texts(language="Telugu", honorific="sir")]
                    + [(txt, "Telugu") for txt in get_backchannel_pool_texts(language="Telugu")]
                    + [(txt, "English") for txt in get_filler_pool_texts(language="English", honorific="sir")]
                    + [(txt, "English") for txt in get_reaction_pool_texts(language="English", honorific="sir")]
                    + [(txt, "English") for txt in get_backchannel_pool_texts(language="English")]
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
