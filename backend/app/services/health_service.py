"""Health check service reporting API and PostgreSQL readiness."""

from datetime import datetime, timezone
from typing import Any, Dict

from app.core.config import settings
from app.core.database import check_database_connection


def get_health_status() -> Dict[str, Any]:
    """Build structured health payload reflecting real PostgreSQL connectivity."""
    db_status = check_database_connection()
    overall_status = "ok" if db_status["connected"] else "degraded"
    return {
        "status": overall_status,
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "database": db_status,
    }
