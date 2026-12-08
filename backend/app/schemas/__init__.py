"""Pydantic request and response schemas for API endpoints."""

from app.schemas.analytics import AnalyticsData, AnalyticsResponse
from app.schemas.call_schemas import (
    CallDetailOut,
    CallSessionOut,
    CallsListResponse,
    CallStatsOut,
    CallSummaryOut,
    CallSummaryResponse,
    CallTranscriptOut,
    CallTranscriptResponse,
    ExotelDynamicUrlResponse,
    TelephonyStatusResponse,
)
from app.schemas.common import ErrorDetail, ErrorResponse, PhaseStatusResponse
from app.schemas.conversations import (
    ConversationCreate,
    ConversationDetailOut,
    ConversationMessageCreate,
    ConversationMessageOut,
    ConversationOut,
    ConversationsResponse,
    ConversationSummaryOut,
    ConversationSummaryUpsert,
    ConversationUpdate,
)
from app.schemas.customers import (
    CustomerCreate,
    CustomerOut,
    CustomersResponse,
    CustomerUpdate,
)
from app.schemas.dashboard import DashboardMetrics, DashboardStatsResponse
from app.schemas.health import DatabaseHealth, HealthResponse
from app.schemas.knowledge import (
    DocumentChunkOut,
    DocumentChunksResponse,
    KnowledgeDocumentOut,
    KnowledgeDocumentsResponse,
    RagSearchRequest,
    RagSearchResponse,
    RagSearchResultItem,
)
from app.schemas.settings import SettingsOut, SettingsResponse, SettingsUpdate

__all__ = [
    "AnalyticsData",
    "AnalyticsResponse",
    "CallDetailOut",
    "CallSessionOut",
    "CallStatsOut",
    "CallSummaryOut",
    "CallSummaryResponse",
    "CallTranscriptOut",
    "CallTranscriptResponse",
    "CallsListResponse",
    "ExotelDynamicUrlResponse",
    "TelephonyStatusResponse",
    "ConversationCreate",
    "ConversationDetailOut",
    "ConversationMessageCreate",
    "ConversationMessageOut",
    "ConversationOut",
    "ConversationsResponse",
    "ConversationSummaryOut",
    "ConversationSummaryUpsert",
    "ConversationUpdate",
    "CustomerCreate",
    "CustomerOut",
    "CustomersResponse",
    "CustomerUpdate",
    "DashboardMetrics",
    "DashboardStatsResponse",
    "DatabaseHealth",
    "ErrorDetail",
    "ErrorResponse",
    "HealthResponse",
    "DocumentChunkOut",
    "DocumentChunksResponse",
    "KnowledgeDocumentOut",
    "KnowledgeDocumentsResponse",
    "PhaseStatusResponse",
    "RagSearchRequest",
    "RagSearchResponse",
    "RagSearchResultItem",
    "SettingsOut",
    "SettingsResponse",
    "SettingsUpdate",
]
