"""Add MyShopzzy sales CRM lead qualification fields across customers, conversation summaries, and call summaries.

Revision ID: 0008_myshopzzy_sales_crm
Revises: 0007_add_speech_pace_setting
Create Date: 2026-12-11
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0008_myshopzzy_sales_crm"
down_revision: Union[str, None] = "0007_add_speech_pace_setting"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Customers / Sales Leads CRM columns
    op.add_column("customers", sa.Column("business_name", sa.String(length=160), nullable=True))
    op.add_column("customers", sa.Column("business_type", sa.String(length=120), nullable=True))
    op.add_column("customers", sa.Column("city", sa.String(length=100), nullable=True))
    op.add_column("customers", sa.Column("selling_channels", sa.String(length=200), nullable=True))
    op.add_column("customers", sa.Column("product_count", sa.String(length=60), nullable=True))
    op.add_column(
        "customers",
        sa.Column("lead_status", sa.String(length=20), nullable=False, server_default="Warm"),
    )
    op.add_column("customers", sa.Column("business_requirements", sa.Text(), nullable=True))
    op.add_column("customers", sa.Column("interested_plan", sa.String(length=60), nullable=True))
    op.add_column("customers", sa.Column("recommended_plan", sa.String(length=60), nullable=True))
    op.add_column(
        "customers",
        sa.Column("follow_up_status", sa.String(length=40), nullable=False, server_default="Pending"),
    )
    op.add_column(
        "customers",
        sa.Column("callback_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column("customers", sa.Column("callback_preferred_time", sa.String(length=120), nullable=True))
    op.add_column("customers", sa.Column("call_outcome", sa.String(length=80), nullable=True))
    op.add_column("customers", sa.Column("additional_notes", sa.Text(), nullable=True))
    op.create_index("ix_customers_lead_status", "customers", ["lead_status"], unique=False)

    # ConversationSummary CRM columns
    op.add_column("conversation_summaries", sa.Column("lead_status", sa.String(length=20), nullable=True))
    op.add_column("conversation_summaries", sa.Column("business_type", sa.String(length=120), nullable=True))
    op.add_column("conversation_summaries", sa.Column("recommended_plan", sa.String(length=60), nullable=True))
    op.add_column("conversation_summaries", sa.Column("call_outcome", sa.String(length=80), nullable=True))
    op.add_column(
        "conversation_summaries",
        sa.Column("callback_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column("conversation_summaries", sa.Column("callback_preferred_time", sa.String(length=120), nullable=True))

    # CallSummary CRM columns
    op.add_column("call_summaries", sa.Column("lead_status", sa.String(length=20), nullable=True))
    op.add_column("call_summaries", sa.Column("business_type", sa.String(length=120), nullable=True))
    op.add_column("call_summaries", sa.Column("recommended_plan", sa.String(length=60), nullable=True))
    op.add_column("call_summaries", sa.Column("call_outcome", sa.String(length=80), nullable=True))


def downgrade() -> None:
    op.drop_column("call_summaries", "call_outcome")
    op.drop_column("call_summaries", "recommended_plan")
    op.drop_column("call_summaries", "business_type")
    op.drop_column("call_summaries", "lead_status")

    op.drop_column("conversation_summaries", "callback_preferred_time")
    op.drop_column("conversation_summaries", "callback_requested")
    op.drop_column("conversation_summaries", "call_outcome")
    op.drop_column("conversation_summaries", "recommended_plan")
    op.drop_column("conversation_summaries", "business_type")
    op.drop_column("conversation_summaries", "lead_status")

    op.drop_index("ix_customers_lead_status", table_name="customers")
    op.drop_column("customers", "additional_notes")
    op.drop_column("customers", "call_outcome")
    op.drop_column("customers", "callback_preferred_time")
    op.drop_column("customers", "callback_requested")
    op.drop_column("customers", "follow_up_status")
    op.drop_column("customers", "recommended_plan")
    op.drop_column("customers", "interested_plan")
    op.drop_column("customers", "business_requirements")
    op.drop_column("customers", "lead_status")
    op.drop_column("customers", "product_count")
    op.drop_column("customers", "selling_channels")
    op.drop_column("customers", "city")
    op.drop_column("customers", "business_type")
    op.drop_column("customers", "business_name")
