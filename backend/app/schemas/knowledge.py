"""Knowledge base document, chunk, and RAG retrieval schemas."""

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeDocumentOut(BaseModel):
    """Serialized knowledge document record."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    document_title: Optional[str] = None
    file_type: str
    file_size_bytes: int
    customer_id: Optional[UUID] = None
    processing_status: str
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class KnowledgeDocumentsResponse(BaseModel):
    """Response model for GET /api/v1/knowledge/documents."""

    status: str = "ok"
    implemented: bool = True
    items: List[KnowledgeDocumentOut] = Field(default_factory=list)
    total: int = 0
    limit: int = 20
    offset: int = 0


class DocumentChunkOut(BaseModel):
    """Serialized text chunk belonging to a KnowledgeDocument."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    chunk_index: int
    page_number: Optional[int] = None
    content: str
    token_count: int
    embedding_model: Optional[str] = None
    embedding_dim: Optional[int] = None
    created_at: datetime


class DocumentChunksResponse(BaseModel):
    """Response model for GET /api/v1/knowledge/documents/{id}/chunks."""

    status: str = "ok"
    document_id: UUID
    document_name: str
    items: List[DocumentChunkOut] = Field(default_factory=list)
    total: int = 0


class RagSearchRequest(BaseModel):
    """Payload for POST /api/v1/knowledge/search."""

    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    customer_id: Optional[UUID] = None


class RagSearchResultItem(BaseModel):
    """Single retrieved chunk with relevance score."""

    chunk_id: UUID | str
    document_id: UUID | str
    document_name: str
    file_type: str
    chunk_index: int
    page_number: Optional[int] = None
    token_count: int
    score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    content: str


class RagSearchResponse(BaseModel):
    """Response model for RAG knowledge retrieval."""

    status: str = "ok"
    implemented: bool = True
    query: str
    top_k: int
    total_chunks_searched: int
    retrieval_mode: str = "hybrid_vector_bm25"
    results: List[RagSearchResultItem] = Field(default_factory=list)
