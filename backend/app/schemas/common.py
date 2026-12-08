"""Shared Pydantic base schemas."""

from typing import Any, Optional
from pydantic import BaseModel


class PhaseStatusResponse(BaseModel):
    """Explicit status wrapper for unimplemented Phase 1 endpoints."""

    status: str = "not_implemented"
    implemented: bool = False
    phase: str = "phase_1_foundation"
    message: str


class ErrorDetail(BaseModel):
    """Structured error object returned by global exception handlers."""

    code: str
    message: str
    details: Optional[Any] = None


class ErrorResponse(BaseModel):
    """Standardized API error envelope."""

    status: str = "error"
    error: ErrorDetail
