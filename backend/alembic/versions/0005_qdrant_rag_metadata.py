"""Add page_number on document_chunks and customer_id/document_title on knowledge_documents.

Revision ID: 0005_qdrant_rag_metadata
Revises: 0004_document_chunk_embeddings
Create Date: 2026-12-08
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005_qdrant_rag_metadata"
down_revision: Union[str, None] = "0004_document_chunk_embeddings"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("knowledge_documents", sa.Column("document_title", sa.String(length=255), nullable=True))
    op.add_column(
        "knowledge_documents",
        sa.Column(
            "customer_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("customers.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.create_index("ix_knowledge_documents_customer_id", "knowledge_documents", ["customer_id"])
    op.add_column("document_chunks", sa.Column("page_number", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("document_chunks", "page_number")
    op.drop_index("ix_knowledge_documents_customer_id", table_name="knowledge_documents")
    op.drop_column("knowledge_documents", "customer_id")
    op.drop_column("knowledge_documents", "document_title")
