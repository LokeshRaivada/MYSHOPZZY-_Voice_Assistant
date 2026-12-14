"""Knowledge document upload, chunking, gemini-embedding-2 + Qdrant indexing, and hybrid RAG search."""

import json
from pathlib import Path
import re
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import uuid

from fastapi import UploadFile, status
from qdrant_client import models
from sqlalchemy.orm import Session

from app.core.config import BACKEND_ROOT
from app.core.exceptions import AppException
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.repositories.knowledge_repository import KnowledgeRepository
from app.services.qdrant_service import (
    build_point_id,
    compute_content_hash,
    delete_document_points,
    replace_document_points,
)
from app.services.rag_service import (
    chunk_structured_segments,
    extract_structured_segments,
    generate_embeddings,
    rank_chunks_bm25,
    rank_chunks_hybrid,
)

_CORPUS_CACHE: Dict[Tuple[str, str], Tuple[Tuple[int, str, int], List[Tuple[Any, Any]]]] = {}
_CORPUS_CACHE_MAX = 24
_FINGERPRINT_CACHE: Dict[Tuple[str, str], Tuple[float, Tuple[int, str, int]]] = {}
_FINGERPRINT_TTL_SECONDS = 60.0
_HYBRID_RESULT_CACHE: Dict[Tuple[str, str, Tuple[int, str, int], int, str], Tuple[float, int, List[Dict], str]] = {}
_HYBRID_RESULT_TTL_SECONDS = 300.0
_HYBRID_RESULT_MAX = 256
_QUERY_FILLER_TOKENS = {
    "what", "where", "when", "who", "how", "why", "which", "is", "are", "was",
    "were", "do", "does", "did", "can", "could", "would", "should", "will",
    "you", "your", "the", "a", "an", "in", "on", "at", "of", "for", "to",
    "about", "me", "please", "tell", "explain", "describe", "give", "share",
}


def _canonical_topic_key(query: str) -> str:
    tokens = [
        tok for tok in re.findall(r"[a-z0-9\u0900-\u097F\u0C00-\u0C7F]+", (query or "").lower())
        if tok not in _QUERY_FILLER_TOKENS and len(tok) >= 2
    ]
    if not tokens or len(tokens) > 8:
        return " ".join((query or "").strip().lower().split())
    return " ".join(sorted(dict.fromkeys(tokens)))


def _invalidate_knowledge_caches() -> None:
    _CORPUS_CACHE.clear()
    _FINGERPRINT_CACHE.clear()
    _HYBRID_RESULT_CACHE.clear()
    try:
        from app.services.voice_orchestrator import invalidate_doc_terms_cache

        invalidate_doc_terms_cache()
    except Exception:
        pass


def _snapshot_rows(
    raw_rows: List[Tuple[DocumentChunk, KnowledgeDocument]],
) -> List[Tuple[Any, Any]]:
    doc_cache: Dict[Any, Any] = {}
    snapshots: List[Tuple[Any, Any]] = []
    for chunk, doc in raw_rows:
        doc_snap = doc_cache.get(doc.id)
        if doc_snap is None:
            doc_snap = SimpleNamespace(
                id=doc.id,
                name=doc.name,
                file_type=doc.file_type,
                customer_id=doc.customer_id,
            )
            doc_cache[doc.id] = doc_snap
        chunk_snap = SimpleNamespace(
            id=chunk.id,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            token_count=chunk.token_count,
            content=chunk.content,
        )
        snapshots.append((chunk_snap, doc_snap))
    return snapshots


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
    """Handles PDF/DOCX uploads, PostgreSQL metadata, and Qdrant vector indexing + hybrid retrieval."""

    def __init__(self, db: Session) -> None:
        self.db = db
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
            structured = extract_structured_segments(file_path, doc.file_type)
            chunked_segments = chunk_structured_segments(structured)
            if not chunked_segments:
                return self.repo.replace_chunks(doc, [], "empty_text")

            doc_title = doc.document_title or doc.name.replace("_", " ").replace("-", " ")
            embed_inputs = [f"{doc_title}\n{seg}" for _page, seg in chunked_segments]
            vectors, embed_model = await generate_embeddings(
                embed_inputs, task_type="RETRIEVAL_DOCUMENT"
            )

            chunk_rows: List[DocumentChunk] = []
            qdrant_points: List[models.PointStruct] = []
            customer_str = str(doc.customer_id) if doc.customer_id else None

            for idx, (page_num, segment) in enumerate(chunked_segments):
                chunk_uuid = uuid.uuid4()
                vec = vectors[idx] if idx < len(vectors) else None
                chash = compute_content_hash(segment)
                token_count = len(segment.split())

                chunk_rows.append(
                    DocumentChunk(
                        id=chunk_uuid,
                        document_id=doc.id,
                        chunk_index=idx,
                        page_number=page_num,
                        content=segment,
                        token_count=token_count,
                        embedding_json=json.dumps(vec) if vec else None,
                        embedding_model=embed_model if vec else None,
                        embedding_dim=len(vec) if vec else None,
                    )
                )

                if vec is not None:
                    point_id = build_point_id(str(doc.id), idx, chash)
                    qdrant_points.append(
                        models.PointStruct(
                            id=point_id,
                            vector=vec,
                            payload={
                                "document_id": str(doc.id),
                                "chunk_id": str(chunk_uuid),
                                "chunk_index": idx,
                                "source_filename": doc.name,
                                "source_type": doc.file_type,
                                "page_number": page_num,
                                "document_title": doc_title,
                                "content": segment,
                                "content_hash": chash,
                                "customer_id": customer_str,
                                "tenant_id": customer_str or "global",
                                "embedding_model": embed_model,
                                "embedding_dim": len(vec),
                                "token_count": token_count,
                            },
                        )
                    )

            if qdrant_points:
                await replace_document_points(str(doc.id), qdrant_points)

            _invalidate_knowledge_caches()
            return self.repo.replace_chunks(doc, chunk_rows, "indexed")
        except Exception:
            return self.repo.replace_chunks(doc, [], "error")

    async def upload_document(
        self,
        file: UploadFile,
        *,
        customer_id: Optional[uuid.UUID] = None,
        document_title: Optional[str] = None,
    ) -> KnowledgeDocument:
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
            document_title=document_title or original_name,
            file_type=ALLOWED_EXTENSIONS[ext],
            file_size_bytes=len(content),
            storage_path=str(target_path),
            customer_id=customer_id,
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
        self,
        query: str,
        *,
        top_k: int = 4,
        customer_id: Optional[uuid.UUID] = None,
    ) -> Tuple[int, List[Dict]]:
        """Synchronous BM25 retrieval helper."""
        rows = self.repo.list_all_chunks_with_docs(customer_id=customer_id)
        ranked = rank_chunks_bm25(query, rows, top_k=top_k)
        return len(rows), ranked

    def _load_cached_corpus(
        self, customer_id: Optional[uuid.UUID] = None
    ) -> Tuple[str, str, Tuple[int, str, int], List[Tuple[Any, Any]]]:
        try:
            bind_obj = self.repo.db.get_bind()
            bind_key = f"{bind_obj.url}#{id(bind_obj)}"
        except Exception:
            bind_key = "default"
        cust_key = str(customer_id) if customer_id else "__all__"
        cache_key = (bind_key, cust_key)
        now = time.monotonic()
        fp_cached = _FINGERPRINT_CACHE.get(cache_key)
        if fp_cached is not None and (now - fp_cached[0]) <= _FINGERPRINT_TTL_SECONDS:
            fingerprint = fp_cached[1]
        else:
            fingerprint = self.repo.get_corpus_fingerprint(customer_id=customer_id)
            if len(_FINGERPRINT_CACHE) > 64:
                _FINGERPRINT_CACHE.clear()
            _FINGERPRINT_CACHE[cache_key] = (now, fingerprint)

        cached = _CORPUS_CACHE.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            rows = cached[1]
        else:
            raw_rows = self.repo.list_all_chunks_with_docs(customer_id=customer_id)
            rows = _snapshot_rows(raw_rows)
            if len(_CORPUS_CACHE) >= _CORPUS_CACHE_MAX:
                _CORPUS_CACHE.clear()
            _CORPUS_CACHE[cache_key] = (fingerprint, rows)
        return bind_key, cust_key, fingerprint, rows

    def corpus_contains_any(
        self,
        terms: List[str],
        *,
        customer_id: Optional[uuid.UUID] = None,
    ) -> bool:
        """Fast in-RAM check for explicit terms across uploaded chunks before calling remote vector search."""
        if not terms:
            return False
        try:
            _bk, _ck, _fp, rows = self._load_cached_corpus(customer_id=customer_id)
            if not rows:
                return False
            lower_terms = [t.lower() for t in terms if t]
            return any(
                any(term in (chunk.content or "").lower() for term in lower_terms)
                for chunk, _doc in rows
            )
        except Exception:
            return True

    async def search_knowledge_hybrid(
        self,
        query: str,
        *,
        top_k: int = 4,
        customer_id: Optional[uuid.UUID] = None,
        fast_lexical_threshold: Optional[float] = None,
    ) -> Tuple[int, List[Dict], str]:
        """Hybrid Qdrant vector + lexical retrieval across stored chunks with customer filtering."""
        now = time.monotonic()
        bind_key, cust_key, fingerprint, rows = self._load_cached_corpus(customer_id=customer_id)
        norm_query = " ".join((query or "").strip().lower().split())
        topic_key = _canonical_topic_key(query)
        for qkey in (norm_query, f"topic:{topic_key}"):
            rag_cache_key = (bind_key, cust_key, fingerprint, int(top_k), qkey)
            cached_hit = _HYBRID_RESULT_CACHE.get(rag_cache_key)
            if cached_hit is not None:
                cached_at, c_total, c_ranked, c_mode = cached_hit
                if (now - cached_at) <= _HYBRID_RESULT_TTL_SECONDS:
                    return c_total, [dict(r) for r in c_ranked], c_mode
                _HYBRID_RESULT_CACHE.pop(rag_cache_key, None)

        # Unambiguous lexical topic fast path for low-latency voice turns on curated KB_TOPIC docs
        if fast_lexical_threshold is not None and rows:
            has_structured_topics = any(
                (ch.content or "").startswith("KB_TOPIC:") for ch, _d in rows
            )
            if has_structured_topics:
                effective_top_k = min(3, max(2, int(top_k)))
                bm25_hits = rank_chunks_bm25(query, rows, top_k=effective_top_k)
                if bm25_hits and float(bm25_hits[0].get("score") or 0.0) >= fast_lexical_threshold:
                    top1_sc = float(bm25_hits[0].get("score") or 0.0)
                    top2_sc = float(bm25_hits[1].get("score") or 0.0) if len(bm25_hits) > 1 else 0.0
                    if top2_sc <= 0.0 or top1_sc >= top2_sc * 1.08 or (top1_sc >= 2.6 and top2_sc >= 2.0):
                        payload = (
                            time.monotonic(),
                            len(rows),
                            [dict(r) for r in bm25_hits],
                            "bm25_fast_topic",
                        )
                        _HYBRID_RESULT_CACHE[(bind_key, cust_key, fingerprint, int(top_k), norm_query)] = payload
                        _HYBRID_RESULT_CACHE[(bind_key, cust_key, fingerprint, int(top_k), f"topic:{topic_key}")] = payload
                        return len(rows), bm25_hits, "bm25_fast_topic"

        ranked, retrieval_mode = await rank_chunks_hybrid(
            query, rows, top_k=top_k, customer_id=customer_id
        )
        if len(_HYBRID_RESULT_CACHE) >= _HYBRID_RESULT_MAX:
            _HYBRID_RESULT_CACHE.clear()
        payload = (time.monotonic(), len(rows), [dict(r) for r in ranked], retrieval_mode)
        _HYBRID_RESULT_CACHE[(bind_key, cust_key, fingerprint, int(top_k), norm_query)] = payload
        _HYBRID_RESULT_CACHE[(bind_key, cust_key, fingerprint, int(top_k), f"topic:{topic_key}")] = payload
        return len(rows), ranked, retrieval_mode

    async def delete_document_async(self, document_id: uuid.UUID) -> None:
        doc = self.repo.get_by_id(document_id)
        if doc is None:
            raise AppException(
                message="Knowledge document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="DOCUMENT_NOT_FOUND",
            )
        await delete_document_points(str(doc.id))
        if doc.storage_path:
            file_path = Path(doc.storage_path)
            if file_path.exists() and file_path.is_file():
                file_path.unlink(missing_ok=True)
        self.repo.delete(doc)
        _invalidate_knowledge_caches()

    def delete_document(self, document_id: uuid.UUID) -> None:
        from app.services.qdrant_service import _delete_document_points_sync

        doc = self.repo.get_by_id(document_id)
        if doc is None:
            raise AppException(
                message="Knowledge document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="DOCUMENT_NOT_FOUND",
            )
        _delete_document_points_sync(str(doc.id))
        if doc.storage_path:
            file_path = Path(doc.storage_path)
            if file_path.exists() and file_path.is_file():
                file_path.unlink(missing_ok=True)
        self.repo.delete(doc)
        _invalidate_knowledge_caches()
