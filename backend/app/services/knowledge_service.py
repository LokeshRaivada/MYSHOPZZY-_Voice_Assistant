"""Knowledge document upload, text extraction, chunking, embedding generation, and hybrid RAG search service."""

import json
import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import BACKEND_ROOT
from app.core.exceptions import AppException
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.repositories.knowledge_repository import KnowledgeRepository
from app.services.rag_service import (
    chunk_text,
    extract_text_from_file,
    generate_embeddings,
    rank_chunks_bm25,
    rank_chunks_hybrid,
)

ALLOWED_EXTENSIONS = {
    ".pdf": "PDF",
    ".docx": "DOCX",
    ".doc": "DOCX",
}
UPLOAD_DIR = BACKEND_ROOT / "uploads"


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or "document"


class KnowledgeService:
    """Handles PDF/DOCX uploads, chunk & embedding indexing, and hybrid RAG retrieval in PostgreSQL."""

    def __init__(self, db: Session) -> None:
        self.repo = KnowledgeRepository(db)

    def list_documents(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        search: Optional[str] = None,
        file_type: Optional[str] = None,
    ) -> Tuple[List[KnowledgeDocument], int]:
        return self.repo.list(
            limit=limit, offset=offset, search=search, file_type=file_type
        )

    async def _index_document(self, doc: KnowledgeDocument) -> KnowledgeDocument:
        if not doc.storage_path:
            return self.repo.replace_chunks(doc, [], "missing_file")

        file_path = Path(doc.storage_path)
        if not file_path.exists():
            return self.repo.replace_chunks(doc, [], "missing_file")

        try:
            extracted_text = extract_text_from_file(file_path, doc.file_type)
            segments = chunk_text(extracted_text)
            if not segments:
                return self.repo.replace_chunks(doc, [], "empty_text")

            doc_prefix = doc.name.replace("_", " ").replace("-", " ")
            embed_inputs = [f"{doc_prefix}\n{seg}" for seg in segments]
            vectors, embed_model = await generate_embeddings(embed_inputs)

            chunk_rows = []
            for idx, segment in enumerate(segments):
                vec = vectors[idx] if idx < len(vectors) else None
                chunk_rows.append(
                    DocumentChunk(
                        document_id=doc.id,
                        chunk_index=idx,
                        content=segment,
                        token_count=len(segment.split()),
                        embedding_json=json.dumps(vec) if vec else None,
                        embedding_model=embed_model if vec else None,
                        embedding_dim=len(vec) if vec else None,
                    )
                )
            return self.repo.replace_chunks(doc, chunk_rows, "indexed")
        except Exception:
            return self.repo.replace_chunks(doc, [], "error")

    async def upload_document(self, file: UploadFile) -> KnowledgeDocument:
        original_name = Path(file.filename or "").name
        ext = Path(original_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise AppException(
                message="Only PDF and DOCX documents are supported.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="INVALID_FILE_TYPE",
            )

        content = await file.read()
        if not content:
            raise AppException(
                message="Uploaded document is empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="EMPTY_FILE",
            )

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = _sanitize_filename(original_name)
        stored_filename = f"{uuid.uuid4().hex}_{safe_name}"
        target_path = UPLOAD_DIR / stored_filename
        target_path.write_bytes(content)

        doc = KnowledgeDocument(
            name=original_name,
            file_type=ALLOWED_EXTENSIONS[ext],
            file_size_bytes=len(content),
            storage_path=str(target_path),
            processing_status="processing",
            chunk_count=0,
        )
        created_doc = self.repo.create(doc)
        return await self._index_document(created_doc)

    async def reindex_document(self, document_id: uuid.UUID) -> KnowledgeDocument:
        doc = self.repo.get_by_id(document_id)
        if doc is None:
            raise AppException(
                message="Knowledge document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="DOCUMENT_NOT_FOUND",
            )
        return await self._index_document(doc)

    def get_document_chunks(
        self, document_id: uuid.UUID
    ) -> Tuple[KnowledgeDocument, List[DocumentChunk]]:
        doc = self.repo.get_by_id(document_id)
        if doc is None:
            raise AppException(
                message="Knowledge document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="DOCUMENT_NOT_FOUND",
            )
        return doc, self.repo.get_chunks_by_document(document_id)

    def search_knowledge(
        self, query: str, *, top_k: int = 4
    ) -> Tuple[int, List[Dict]]:
        """Synchronous BM25 retrieval helper."""
        rows = self.repo.list_all_chunks_with_docs()
        ranked = rank_chunks_bm25(query, rows, top_k=top_k)
        return len(rows), ranked

    async def search_knowledge_hybrid(
        self, query: str, *, top_k: int = 4
    ) -> Tuple[int, List[Dict], str]:
        """Hybrid vector cosine similarity + BM25 retrieval across stored PostgreSQL chunks."""
        rows = self.repo.list_all_chunks_with_docs()
        ranked, retrieval_mode = await rank_chunks_hybrid(query, rows, top_k=top_k)
        return len(rows), ranked, retrieval_mode

    def delete_document(self, document_id: uuid.UUID) -> None:
        doc = self.repo.get_by_id(document_id)
        if doc is None:
            raise AppException(
                message="Knowledge document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="DOCUMENT_NOT_FOUND",
            )

        if doc.storage_path:
            file_path = Path(doc.storage_path)
            if file_path.exists() and file_path.is_file():
                file_path.unlink(missing_ok=True)

        self.repo.delete(doc)
