"""Add speech_pace setting to application_settings.

Revision ID: 0007_add_speech_pace_setting
Revises: 0006_voice_profiles
Create Date: 2026-12-09
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0007_add_speech_pace_setting"
down_revision: Union[str, None] = "0006_voice_profiles"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "application_settings",
        sa.Column(
            "speech_pace",
            sa.Float(),
            nullable=False,
            server_default="1.2",
        ),
    )


def downgrade() -> None:
    op.drop_column("application_settings", "speech_pace")
