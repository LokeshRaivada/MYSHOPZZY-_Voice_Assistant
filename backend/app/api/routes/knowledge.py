"""Knowledge base document, chunk inspection, and RAG retrieval endpoints."""

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.database import get_db
from app.schemas.knowledge import (
    DocumentChunkOut,
    DocumentChunksResponse,
    KnowledgeDocumentOut,
    KnowledgeDocumentsResponse,
    RagSearchRequest,
    RagSearchResponse,
    RagSearchResultItem,
)
from app.services.knowledge_service import KnowledgeService

router = APIRouter(
    prefix="/knowledge",
    tags=["Knowledge Base"],
    dependencies=[Depends(require_admin)],
)


@router.get(
    "/documents",
    response_model=KnowledgeDocumentsResponse,
    summary="List Knowledge Base Documents",
)
async def list_knowledge_documents(
    limit: int = Query(default=20, ge=1, le=100, description="Maximum items to return."),
    offset: int = Query(default=0, ge=0, description="Pagination offset."),
    search: Optional[str] = Query(default=None, description="Search by filename."),
    file_type: Optional[str] = Query(default=None, description="Filter by PDF or DOCX."),
    db: Session = Depends(get_db),
) -> KnowledgeDocumentsResponse:
    items, total = KnowledgeService(db).list_documents(
        limit=limit, offset=offset, search=search, file_type=file_type
    )
    return KnowledgeDocumentsResponse(
        status="ok",
        implemented=True,
        items=[KnowledgeDocumentOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/upload",
    response_model=KnowledgeDocumentOut,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and Index PDF or DOCX Document",
)
async def upload_knowledge_document(
    file: UploadFile = File(...),
    customer_id: Optional[UUID] = Query(default=None, description="Optional customer tenant scope."),
    db: Session = Depends(get_db),
) -> KnowledgeDocumentOut:
    doc = await KnowledgeService(db).upload_document(file, customer_id=customer_id)
    return KnowledgeDocumentOut.model_validate(doc)


@router.get(
    "/documents/{document_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="List Extracted Chunks for Document",
)
async def get_document_chunks(
    document_id: UUID,
    db: Session = Depends(get_db),
) -> DocumentChunksResponse:
    doc, chunks = KnowledgeService(db).get_document_chunks(document_id)
    return DocumentChunksResponse(
        status="ok",
        document_id=doc.id,
        document_name=doc.name,
        items=[DocumentChunkOut.model_validate(c) for c in chunks],
        total=len(chunks),
    )


@router.post(
    "/documents/{document_id}/reindex",
    response_model=KnowledgeDocumentOut,
    summary="Re-extract, Re-chunk, and Re-embed Document",
)
async def reindex_knowledge_document(
    document_id: UUID,
    db: Session = Depends(get_db),
) -> KnowledgeDocumentOut:
    doc = await KnowledgeService(db).reindex_document(document_id)
    return KnowledgeDocumentOut.model_validate(doc)


@router.post(
    "/search",
    response_model=RagSearchResponse,
    summary="Search Knowledge Base Chunks (Hybrid Vector + BM25 RAG)",
)
async def search_knowledge_post(
    payload: RagSearchRequest,
    db: Session = Depends(get_db),
) -> RagSearchResponse:
    total_searched, results, retrieval_mode = await KnowledgeService(
        db
    ).search_knowledge_hybrid(payload.query, top_k=payload.top_k, customer_id=payload.customer_id)
    return RagSearchResponse(
        status="ok",
        implemented=True,
        query=payload.query,
        top_k=payload.top_k,
        total_chunks_searched=total_searched,
        retrieval_mode=retrieval_mode,
        results=[RagSearchResultItem(**item) for item in results],
    )


@router.get(
    "/search",
    response_model=RagSearchResponse,
    summary="Search Knowledge Base Chunks via Query String",
)
async def search_knowledge_get(
    q: str = Query(..., min_length=1, max_length=1000, description="Search query."),
    top_k: int = Query(default=4, ge=1, le=20, description="Max chunks to return."),
    customer_id: Optional[UUID] = Query(default=None, description="Optional customer filter."),
    db: Session = Depends(get_db),
) -> RagSearchResponse:
    total_searched, results, retrieval_mode = await KnowledgeService(
        db
    ).search_knowledge_hybrid(q, top_k=top_k, customer_id=customer_id)
    return RagSearchResponse(
        status="ok",
        implemented=True,
        query=q,
        top_k=top_k,
        total_chunks_searched=total_searched,
        retrieval_mode=retrieval_mode,
        results=[RagSearchResultItem(**item) for item in results],
    )


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete Knowledge Base Document",
)
async def delete_knowledge_document(
    document_id: UUID,
    db: Session = Depends(get_db),
) -> Response:
    await KnowledgeService(db).delete_document_async(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
