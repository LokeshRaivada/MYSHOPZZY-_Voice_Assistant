"""Dashboard and analytics SQLAlchemy aggregation service."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Dict, Literal

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.models.conversation import Conversation
from app.models.customer import Customer
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.models.user import User
from app.schemas.analytics import (
    AnalyticsData,
    AnalyticsSummary,
    CallVolumePoint,
    CategoryBreakdown,
    DurationTrendPoint,
)
from app.schemas.dashboard import (
    DashboardMetrics,
    LanguageUsageItem,
    RecentConversationSummary,
)
from app.services.conversation_service import LIVE_STATUSES


class AnalyticsService:
    """Computes real dashboard and analytics aggregates from PostgreSQL."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_dashboard_stats(self) -> DashboardMetrics:
        rows = list(
            self.db.execute(
                select(Conversation)
                .options(joinedload(Conversation.customer))
                .order_by(desc(Conversation.started_at))
            )
            .scalars()
            .all()
        )
        total_calls = len(rows)
        active_conversations = sum(1 for r in rows if r.status in LIVE_STATUSES)
        resolved_conversations = sum(1 for r in rows if r.status == "resolved")
        avg_duration = (
            round(sum(r.duration_seconds for r in rows) / total_calls, 1)
            if total_calls > 0
            else 0.0
        )
        resolution_rate = (
            round((resolved_conversations / total_calls) * 100, 1)
            if total_calls > 0
            else 0.0
        )

        total_customers = int(
            self.db.execute(select(func.count(Customer.id))).scalar() or 0
        )
        total_registered_users = int(
            self.db.execute(
                select(func.count(User.id)).where(User.role == "CUSTOMER")
            ).scalar()
            or 0
        )
        knowledge_documents = int(
            self.db.execute(select(func.count(KnowledgeDocument.id))).scalar() or 0
        )
        knowledge_chunks = int(
            self.db.execute(select(func.count(DocumentChunk.id))).scalar() or 0
        )

        lang_counts: Dict[str, int] = defaultdict(int)
        for r in rows:
            lang_counts[r.language or "English"] += 1

        language_usage = [
            LanguageUsageItem(
                language=lang,
                count=count,
                percentage=round((count / total_calls) * 100, 1) if total_calls > 0 else 0.0,
            )
            for lang, count in sorted(
                lang_counts.items(), key=lambda item: item[1], reverse=True
            )
        ]

        recent_conversations = [
            RecentConversationSummary(
                id=r.id,
                customer_id=r.customer_id,
                customer_name=r.customer.name if r.customer else "Customer",
                channel=r.channel,
                enquiry_category=r.enquiry_category,
                language=r.language,
                status=r.status,
                duration_seconds=r.duration_seconds,
                started_at=r.started_at,
            )
            for r in rows[:8]
        ]

        return DashboardMetrics(
            total_calls=total_calls,
            active_conversations=active_conversations,
            resolved_conversations=resolved_conversations,
            avg_call_duration_seconds=avg_duration,
            ai_resolution_rate=resolution_rate,
            total_customers=total_customers,
            total_registered_users=total_registered_users,
            total_conversations=total_calls,
            completed_conversations=resolved_conversations,
            knowledge_documents=knowledge_documents,
            knowledge_chunks=knowledge_chunks,
            language_usage=language_usage,
            recent_conversations=recent_conversations,
        )

    def get_analytics(self, timeframe: Literal["daily", "weekly"]) -> AnalyticsData:
        now = datetime.now(timezone.utc)
        cutoff = now - (timedelta(days=1) if timeframe == "daily" else timedelta(days=7))
        stmt = select(Conversation).where(Conversation.started_at >= cutoff)
        rows = list(self.db.execute(stmt).scalars().all())

        total_calls = len(rows)
        resolved_calls = sum(1 for r in rows if r.status == "resolved")
        transferred_calls = sum(1 for r in rows if r.status == "transferred")
        avg_duration_sec = (
            round(sum(r.duration_seconds for r in rows) / total_calls, 1)
            if total_calls > 0
            else 0.0
        )

        buckets: Dict[str, dict] = defaultdict(
            lambda: {"total": 0, "resolved": 0, "transferred": 0, "duration_sum": 0}
        )
        category_counts: Dict[str, int] = defaultdict(int)

        for row in rows:
            dt = row.started_at
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            label = dt.strftime("%H:00") if timeframe == "daily" else dt.strftime("%a")
            buckets[label]["total"] += 1
            buckets[label]["duration_sum"] += row.duration_seconds
            if row.status == "resolved":
                buckets[label]["resolved"] += 1
            elif row.status == "transferred":
                buckets[label]["transferred"] += 1

            cat_name = row.enquiry_category or "Uncategorized"
            category_counts[cat_name] += 1

        call_volume = [
            CallVolumePoint(
                label=label,
                total=vals["total"],
                resolved=vals["resolved"],
                transferred=vals["transferred"],
            )
            for label, vals in buckets.items()
        ]

        duration_trend = [
            DurationTrendPoint(
                label=label,
                minutes=round((vals["duration_sum"] / vals["total"]) / 60.0, 2)
                if vals["total"] > 0
                else 0.0,
            )
            for label, vals in buckets.items()
        ]

        categories = [
            CategoryBreakdown(
                name=name,
                count=count,
                percentage=round((count / total_calls) * 100) if total_calls > 0 else 0,
            )
            for name, count in sorted(
                category_counts.items(), key=lambda item: item[1], reverse=True
            )
        ]

        return AnalyticsData(
            summary=AnalyticsSummary(
                total_calls=total_calls,
                resolved_calls=resolved_calls,
                transferred_calls=transferred_calls,
                avg_duration_sec=avg_duration_sec,
            ),
            call_volume=call_volume,
            duration_trend=duration_trend,
            categories=categories,
        )
