"""Health check response schemas."""

from typing import Optional
from pydantic import BaseModel


class DatabaseHealth(BaseModel):
    """PostgreSQL connectivity status."""

    configured: bool
    connected: bool
    status: str
    dialect: Optional[str] = None
    server_version: Optional[str] = None
    detail: str


class HealthResponse(BaseModel):
    """Response model for GET /api/v1/health."""

    status: str
    service: str
    version: str
    environment: str
    timestamp: str
    database: DatabaseHealth
