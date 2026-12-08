"""PDF/DOCX text extraction, chunking, Ollama embedding generation, and hybrid Vector + BM25 RAG retrieval."""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
from httpx import AsyncClient as _RagAsyncClient
import numpy as np
from docx import Document as DocxDocument
from PyPDF2 import PdfReader

from app.core.config import settings
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "what", "how", "can", "you", "your", "our", "we", "do", "does",
}


def extract_text_from_file(file_path: Path, file_type: str) -> str:
    """Extract clean plain text from PDF or DOCX files."""
    if file_type == "PDF":
        reader = PdfReader(str(file_path))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text.strip())
        return "\n\n".join(pages)

    if file_type == "DOCX":
        doc = DocxDocument(str(file_path))
        parts: List[str] = []
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    parts.append(row_text)
        return "\n\n".join(parts)

    return ""


def chunk_text(
    text: str, *, chunk_words: int = 120, overlap_words: int = 25
) -> List[str]:
    """Split extracted text into overlapping word-bounded chunks sized for local embedding models."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    words = normalized.split(" ")
    if len(words) <= chunk_words:
        return [normalized]

    chunks: List[str] = []
    step = max(1, chunk_words - overlap_words)
    start = 0

    while start < len(words):
        end = min(len(words), start + chunk_words)
        segment = " ".join(words[start:end]).strip()
        if segment:
            chunks.append(segment)
        if end >= len(words):
            break
        start += step

    return chunks


def _normalize_vector(vec: List[float]) -> Optional[List[float]]:
    if not vec:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    normalized = arr / norm
    return [round(float(x), 6) for x in normalized.tolist()]


async def generate_embeddings(
    texts: List[str],
    *,
    batch_size: int = 8,
) -> Tuple[List[List[float]], Optional[str]]:
    """Generate normalized dense vector embeddings via local Ollama /api/embed."""
    if not texts:
        return [], None

    provider = (settings.EMBEDDING_PROVIDER or "ollama").strip().lower()
    model_name = (settings.OLLAMA_EMBEDDING_MODEL or "").strip()
    if provider != "ollama" or not model_name:
        return [], None

    base_url = settings.OLLAMA_BASE_URL.rstrip("/")
    all_vectors: List[List[float]] = []

    try:
        async with _RagAsyncClient(
            timeout=httpx.Timeout(settings.EMBEDDING_TIMEOUT_SECONDS, connect=3.0),
            trust_env=False,
        ) as client:
            for idx in range(0, len(texts), batch_size):
                batch = texts[idx : idx + batch_size]
                res = await client.post(
                    f"{base_url}/api/embed",
                    json={
                        "model": model_name,
                        "input": batch,
                        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
                    },
                )
                if res.status_code != 200:
                    return [], None
                payload = res.json()
                raw_vecs = payload.get("embeddings") or []
                if len(raw_vecs) != len(batch):
                    return [], None
                for raw in raw_vecs:
                    normed = _normalize_vector(raw)
                    if normed is None:
                        return [], None
                    all_vectors.append(normed)
    except Exception:
        return [], None

    return all_vectors, model_name


def _tokenize(text: str) -> List[str]:
    tokens = TOKEN_PATTERN.findall(text.lower())
    normalized: List[str] = []
    for t in tokens:
        if t in STOPWORDS or len(t) <= 1:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            normalized.append(t[:-1])
        else:
            normalized.append(t)
    return normalized or tokens


def _compute_bm25_scores(
    query: str,
    rows: List[Tuple[DocumentChunk, KnowledgeDocument]],
) -> Tuple[Dict[int, float], float]:
    """Compute BM25 lexical scores keyed by row index."""
    if not rows:
        return {}, 0.0

    query_tokens = _tokenize(query)
    if not query_tokens:
        return {}, 0.0

    doc_tokens_list = [
        _tokenize(f"{doc.name.replace('_', ' ').replace('-', ' ')} {chunk.content}")
        for chunk, doc in rows
    ]
    num_docs = len(doc_tokens_list)
    avg_len = sum(len(t) for t in doc_tokens_list) / max(1, num_docs)

    doc_freq: Counter = Counter()
    for tokens in doc_tokens_list:
        for term in set(tokens):
            doc_freq[term] += 1

    k1 = 1.5
    b = 0.75
    scores: Dict[int, float] = {}
    query_lower = query.strip().lower()
    max_score = 0.0

    for idx, (chunk, _doc) in enumerate(rows):
        tokens = doc_tokens_list[idx]
        if not tokens:
            continue
        tf_map = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0

        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freq.get(term, 0)
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
            score += idf * ((tf * (k1 + 1.0)) / denom)

        if query_lower in chunk.content.lower():
            score += 1.5

        if score > 0:
            scores[idx] = score
            if score > max_score:
                max_score = score

    return scores, max_score


def rank_chunks_bm25(
    query: str,
    rows: List[Tuple[DocumentChunk, KnowledgeDocument]],
    *,
    top_k: int = 4,
) -> List[Dict]:
    """Rank stored DocumentChunk rows against a user query using BM25."""
    scores, _ = _compute_bm25_scores(query, rows)
    scored = []
    for idx, score in scores.items():
        chunk, doc = rows[idx]
        scored.append(
            {
                "chunk_id": chunk.id,
                "document_id": doc.id,
                "document_name": doc.name,
                "file_type": doc.file_type,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.token_count,
                "score": round(score, 4),
                "vector_score": None,
                "bm25_score": round(score, 4),
                "content": chunk.content,
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


async def rank_chunks_hybrid(
    query: str,
    rows: List[Tuple[DocumentChunk, KnowledgeDocument]],
    *,
    top_k: int = 4,
    min_vector_similarity: float = 0.28,
) -> Tuple[List[Dict], str]:
    """Rank chunks using PostgreSQL stored dense vectors (cosine similarity) + BM25 hybrid scoring."""
    if not rows:
        return [], "none"

    bm25_scores, max_bm25 = _compute_bm25_scores(query, rows)

    # Check if stored vector embeddings exist on any chunk
    parsed_vectors: Dict[int, np.ndarray] = {}
    target_dim: Optional[int] = None
    for idx, (chunk, _doc) in enumerate(rows):
        if not chunk.embedding_json:
            continue
        try:
            vec = json.loads(chunk.embedding_json)
            if isinstance(vec, list) and len(vec) > 0:
                arr = np.asarray(vec, dtype=np.float32)
                if target_dim is None:
                    target_dim = arr.shape[0]
                if arr.shape[0] == target_dim:
                    parsed_vectors[idx] = arr
        except Exception:
            continue

    query_arr: Optional[np.ndarray] = None
    if parsed_vectors:
        q_vecs, _embed_model = await generate_embeddings([query])
        if q_vecs and len(q_vecs[0]) == target_dim:
            query_arr = np.asarray(q_vecs[0], dtype=np.float32)

    if query_arr is None or not parsed_vectors:
        return rank_chunks_bm25(query, rows, top_k=top_k), "bm25_only"

    scored: List[Dict] = []
    for idx, (chunk, doc) in enumerate(rows):
        bm25_raw = bm25_scores.get(idx, 0.0)
        bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0

        c_arr = parsed_vectors.get(idx)
        vec_sim = float(np.dot(query_arr, c_arr)) if c_arr is not None else 0.0

        # Filter out low-confidence noise when neither lexical nor vector threshold matches
        if bm25_raw <= 0.0 and vec_sim < min_vector_similarity:
            continue

        hybrid_score = (0.55 * max(0.0, vec_sim)) + (0.45 * bm25_norm)
        if hybrid_score <= 0.0:
            continue

        scored.append(
            {
                "chunk_id": chunk.id,
                "document_id": doc.id,
                "document_name": doc.name,
                "file_type": doc.file_type,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.token_count,
                "score": round(hybrid_score, 4),
                "vector_score": round(vec_sim, 4) if c_arr is not None else None,
                "bm25_score": round(bm25_raw, 4),
                "content": chunk.content,
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k], "hybrid_vector_bm25"
