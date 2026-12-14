"""Knowledge document and chunk SQLAlchemy repository."""

from typing import List, Optional, Tuple
from uuid import UUID

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.repositories.base import BaseRepository


class KnowledgeRepository(BaseRepository):
    """Database CRUD operations for KnowledgeDocument and DocumentChunk."""

    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def create(self, doc: KnowledgeDocument) -> KnowledgeDocument:
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def get_by_id(self, document_id: UUID) -> Optional[KnowledgeDocument]:
        stmt = select(KnowledgeDocument).where(KnowledgeDocument.id == document_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        search: Optional[str] = None,
        file_type: Optional[str] = None,
    ) -> Tuple[List[KnowledgeDocument], int]:
        filters = []
        if file_type:
            filters.append(KnowledgeDocument.file_type == file_type.upper())
        if search:
            pattern = f"%{search.strip()}%"
            filters.append(KnowledgeDocument.name.ilike(pattern))

        count_stmt = select(func.count(KnowledgeDocument.id)).where(*filters)
        total = self.db.execute(count_stmt).scalar_one()

        items_stmt = (
            select(KnowledgeDocument)
            .where(*filters)
            .order_by(KnowledgeDocument.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(self.db.execute(items_stmt).scalars().all())
        return items, total

    def replace_chunks(
        self,
        doc: KnowledgeDocument,
        chunks: List[DocumentChunk],
        processing_status: str,
    ) -> KnowledgeDocument:
        self.db.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == doc.id)
        )
        for chunk in chunks:
            self.db.add(chunk)

        doc.chunk_count = len(chunks)
        doc.processing_status = processing_status
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)
        return doc

    def get_chunks_by_document(self, document_id: UUID) -> List[DocumentChunk]:
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def get_corpus_fingerprint(self, *, customer_id: Optional[UUID] = None) -> Tuple[int, str, int]:
        """Return a fast (doc_count, latest_doc_ts, chunk_count) fingerprint to avoid redundant chunk loads."""
        doc_filters = []
        if customer_id is not None:
            doc_filters.append(
                or_(
                    KnowledgeDocument.customer_id == customer_id,
                    KnowledgeDocument.customer_id.is_(None),
                )
            )
        doc_stmt = select(
            func.count(KnowledgeDocument.id),
            func.max(KnowledgeDocument.created_at),
        ).where(*doc_filters)
        doc_count, max_created = self.db.execute(doc_stmt).one()

        chunk_stmt = (
            select(func.count(DocumentChunk.id))
            .join(KnowledgeDocument, DocumentChunk.document_id == KnowledgeDocument.id)
            .where(*doc_filters)
        )
        chunk_count = self.db.execute(chunk_stmt).scalar_one()
        return int(doc_count or 0), str(max_created or ""), int(chunk_count or 0)

    def list_all_chunks_with_docs(
        self,
        *,
        customer_id: Optional[UUID] = None,
    ) -> List[Tuple[DocumentChunk, KnowledgeDocument]]:
        stmt = select(DocumentChunk, KnowledgeDocument).join(
            KnowledgeDocument, DocumentChunk.document_id == KnowledgeDocument.id
        )
        if customer_id is not None:
            stmt = stmt.where(
                or_(
                    KnowledgeDocument.customer_id == customer_id,
                    KnowledgeDocument.customer_id.is_(None),
                )
            )
        stmt = stmt.order_by(KnowledgeDocument.created_at.desc(), DocumentChunk.chunk_index.asc())
        return list(self.db.execute(stmt).all())

    def delete(self, doc: KnowledgeDocument) -> None:
        self.db.delete(doc)
        self.db.commit()
