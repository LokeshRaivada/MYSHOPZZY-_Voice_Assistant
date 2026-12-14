"""Centralized API v1 router aggregating all domain route modules."""

from fastapi import APIRouter

from app.api.routes import (
    analytics,
    auth,
    call_routes,
    call_webhook,
    conversations,
    customers,
    dashboard,
    health,
    knowledge,
    settings,
    voice_cloning,
    voice_ws,
)

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(dashboard.router)
api_router.include_router(analytics.router)
api_router.include_router(conversations.router)
api_router.include_router(customers.router)
api_router.include_router(knowledge.router)
api_router.include_router(settings.router)
api_router.include_router(voice_cloning.router)
api_router.include_router(voice_ws.router)
api_router.include_router(call_webhook.router)
api_router.include_router(call_routes.router)
