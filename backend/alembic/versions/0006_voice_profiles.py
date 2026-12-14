"""Create voice_profiles table for Sarvam Instant Voice Cloning profiles.

Revision ID: 0006_voice_profiles
Revises: 0005_qdrant_rag_metadata
Create Date: 2026-12-08
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0006_voice_profiles"
down_revision: Union[str, None] = "0005_qdrant_rag_metadata"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "voice_profiles",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("voice_name", sa.String(length=100), nullable=False),
        sa.Column(
            "provider",
            sa.String(length=60),
            nullable=False,
            server_default="sarvam_voice_cloning",
        ),
        sa.Column("provider_voice_id", sa.String(length=120), nullable=False),
        sa.Column(
            "reference_language",
            sa.String(length=40),
            nullable=False,
            server_default="English",
        ),
        sa.Column(
            "status",
            sa.String(length=40),
            nullable=False,
            server_default="ready",
        ),
        sa.Column(
            "is_active",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_voice_profiles_provider_voice_id",
        "voice_profiles",
        ["provider_voice_id"],
        unique=True,
    )
    op.create_index(
        "ix_voice_profiles_is_active",
        "voice_profiles",
        ["is_active"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_voice_profiles_is_active", table_name="voice_profiles")
    op.drop_index("ix_voice_profiles_provider_voice_id", table_name="voice_profiles")
    op.drop_table("voice_profiles")
