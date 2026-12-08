"""Add persistent embedding columns to document_chunks table.

Revision ID: 0004_document_chunk_embeddings
Revises: 0003_auth_and_audit_schema
Create Date: 2026-12-06
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_document_chunk_embeddings"
down_revision: Union[str, None] = "0003_auth_and_audit_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column("embedding_json", sa.Text(), nullable=True))
    op.add_column(
        "document_chunks", sa.Column("embedding_model", sa.String(length=80), nullable=True)
    )
    op.add_column("document_chunks", sa.Column("embedding_dim", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("document_chunks", "embedding_dim")
    op.drop_column("document_chunks", "embedding_model")
    op.drop_column("document_chunks", "embedding_json")
