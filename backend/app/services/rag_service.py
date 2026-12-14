"""Document extraction, chunking, gemini-embedding-2 generation, and Qdrant hybrid RAG retrieval."""

import asyncio
from collections import Counter
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import uuid

from docx import Document as DocxDocument
from PyPDF2 import PdfReader
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.customer import Customer
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_document import KnowledgeDocument
from app.services.gemini_service import embed_texts_gemini
from app.services.qdrant_service import compute_content_hash, search_vectors

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "what", "how", "can", "you", "your", "our", "we", "do", "does",
}


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace and strip stray control artifacts while preserving readability."""
    text = (raw_text or "").replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_structured_segments(file_path: Path, file_type: str) -> List[Tuple[Optional[int], str]]:
    """Extract cleaned text sections preserving page numbers for PDFs and structure for DOCX."""
    segments: List[Tuple[Optional[int], str]] = []
    if file_type == "PDF":
        reader = PdfReader(str(file_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            cleaned = clean_extracted_text(page.extract_text() or "")
            if cleaned:
                segments.append((page_idx, cleaned))
        return segments

    if file_type == "DOCX":
        doc = DocxDocument(str(file_path))
        cleaned_paragraphs = [
            (para, clean_extracted_text(para.text)) for para in doc.paragraphs
        ]
        cleaned_paragraphs = [(p, t) for p, t in cleaned_paragraphs if t]
        has_kb_topics = any(t.startswith("KB_TOPIC:") for _p, t in cleaned_paragraphs)
        section_heading_re = re.compile(
            r"^(?:\d+(?:\.\d+)?[\.)]?\s+[A-Z]|Objection\s+\d+\s*:|Scenario\s+\d+\s*:)"
        )
        sections: List[Tuple[str, List[str]]] = []
        current_heading = ""
        current_parts: List[str] = []

        for para, cleaned in cleaned_paragraphs:
            if has_kb_topics:
                is_heading = cleaned.startswith("KB_TOPIC:")
            else:
                style_name = (getattr(para.style, "name", "") or "").lower()
                is_heading = style_name.startswith("heading") or bool(section_heading_re.match(cleaned))
            if is_heading and current_parts:
                sections.append((current_heading, current_parts))
                current_heading = cleaned
                current_parts = [cleaned]
            else:
                if is_heading and not current_heading:
                    current_heading = cleaned
                if has_kb_topics and not current_heading and not is_heading:
                    # Skip document title banner lines before the first KB_TOPIC block
                    continue
                current_parts.append(cleaned)

        if current_parts:
            sections.append((current_heading, current_parts))

        if not sections:
            sections = [("", [])]

        table_parts: List[str] = []
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    clean_extracted_text(cell.text) for cell in row.cells if clean_extracted_text(cell.text)
                )
                if row_text:
                    table_parts.append(row_text)
        if table_parts:
            sections.append(("Structured Tables", table_parts))

        joiner = "\n" if has_kb_topics else "\n\n"
        for sec_idx, (_heading, parts) in enumerate(sections, start=1):
            joined = joiner.join(parts).strip()
            if joined:
                segments.append((sec_idx, joined))
        return segments

    return segments


def extract_text_from_file(file_path: Path, file_type: str) -> str:
    """Extract clean plain text from PDF or DOCX files."""
    return "\n\n".join(seg for _page, seg in extract_structured_segments(file_path, file_type))


def chunk_text(
    text: str, *, chunk_words: int = 160, overlap_words: int = 30
) -> List[str]:
    """Split extracted text into overlapping word-bounded chunks."""
    normalized = re.sub(r"\s+", " ", (text or "")).strip()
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


def _split_structured_kb_topic(
    seg_text: str,
    *,
    max_topic_words: int = 340,
    body_chunk_words: int = 220,
    overlap_words: int = 25,
) -> List[str]:
    """Keep structured KB_TOPIC units intact or repeat their header + Spoken Summary if split."""
    words = re.sub(r"\s+", " ", seg_text).strip().split(" ")
    if len(words) <= max_topic_words:
        return [seg_text.strip()]

    lines = [ln.strip() for ln in seg_text.splitlines() if ln.strip()]
    header_lines: List[str] = []
    body_lines: List[str] = []
    in_body = False
    for ln in lines:
        if not in_body and (
            ln.startswith("KB_TOPIC:")
            or ln.startswith("Topic ID:")
            or ln.startswith("Spoken Summary:")
        ):
            header_lines.append(ln)
            continue
        if not in_body and ln.startswith("Common Customer Questions:"):
            body_lines.append(ln)
            continue
        in_body = True
        body_lines.append(ln)

    prefix = "\n".join(header_lines).strip()
    body_chunks = chunk_text(
        "\n".join(body_lines),
        chunk_words=body_chunk_words,
        overlap_words=overlap_words,
    )
    if not body_chunks:
        return [seg_text.strip()]
    if not prefix:
        return body_chunks
    return [f"{prefix}\n{chunk}" for chunk in body_chunks]


def chunk_structured_segments(
    segments: List[Tuple[Optional[int], str]],
    *,
    chunk_words: int = 160,
    overlap_words: int = 30,
) -> List[Tuple[Optional[int], str]]:
    """Chunk extracted sections while preserving source page_number metadata."""
    chunked: List[Tuple[Optional[int], str]] = []
    for page_num, seg_text in segments:
        if (seg_text or "").lstrip().startswith("KB_TOPIC:"):
            for piece in _split_structured_kb_topic(seg_text):
                chunked.append((page_num, piece))
            continue
        for piece in chunk_text(seg_text, chunk_words=chunk_words, overlap_words=overlap_words):
            chunked.append((page_num, piece))
    return chunked


async def generate_embeddings(
    texts: List[str],
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 16,
) -> Tuple[List[List[float]], Optional[str]]:
    """Generate L2-normalized dense embeddings via Gemini gemini-embedding-2."""
    if not texts or not (settings.GEMINI_API_KEY or "").strip():
        return [], None
    try:
        vectors = await embed_texts_gemini(
            texts,
            task_type=task_type,
            dimensions=settings.GEMINI_EMBEDDING_DIMENSIONS,
        )
        return vectors, settings.GEMINI_EMBEDDING_MODEL
    except Exception:
        return [], None


def _tokenize(text: str) -> List[str]:
    tokens = TOKEN_PATTERN.findall((text or "").lower())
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
    """Compute BM25 + exact-name boost lexical scores keyed by row index."""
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

        # Boost exact topic-header matches and multi-word query bigrams so pricing/feature
        # queries rank the matching curated KB_TOPIC first instead of incidental FAQ overlaps.
        first_line = (chunk.content or "").split("\n", 1)[0].lower()
        if first_line:
            header_tokens = set(_tokenize(first_line))
            header_hits = sum(1 for t in set(query_tokens) if t in header_tokens)
            if header_hits:
                score += header_hits * 0.9

        if len(query_tokens) >= 2:
            norm_text = " ".join(tokens)
            for bi_idx in range(len(query_tokens) - 1):
                bigram = f"{query_tokens[bi_idx]} {query_tokens[bi_idx + 1]}"
                if bigram in norm_text:
                    score += 0.65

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
    """Rank stored DocumentChunk rows against a user query using BM25 lexical matching."""
    scores, _ = _compute_bm25_scores(query, rows)
    scored = []
    seen_hashes = set()
    for idx, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        chunk, doc = rows[idx]
        chash = compute_content_hash(chunk.content)
        if chash in seen_hashes:
            continue
        seen_hashes.add(chash)
        scored.append(
            {
                "chunk_id": chunk.id,
                "document_id": doc.id,
                "document_name": doc.name,
                "file_type": doc.file_type,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "token_count": chunk.token_count,
                "score": round(score, 4),
                "vector_score": None,
                "bm25_score": round(score, 4),
                "content": chunk.content,
            }
        )
        if len(scored) >= top_k:
            break
    return scored


async def rank_chunks_hybrid(
    query: str,
    rows: List[Tuple[DocumentChunk, KnowledgeDocument]],
    *,
    top_k: int = 4,
    customer_id: Optional[uuid.UUID] = None,
    min_vector_similarity: Optional[float] = None,
) -> Tuple[List[Dict], str]:
    """Retrieve from Qdrant vector DB with metadata filters + hybrid lexical exact-name reranking."""
    if not rows:
        return [], "none"

    threshold = (
        min_vector_similarity
        if min_vector_similarity is not None
        else settings.RAG_MIN_SCORE
    )
    bm25_scores, max_bm25 = _compute_bm25_scores(query, rows)
    vector_budget = 2.0 if max_bm25 > 0 else 2.5
    try:
        async def _semantic_lookup():
            q_vecs, _embed_model = await generate_embeddings([query], task_type="RETRIEVAL_QUERY")
            if not q_vecs:
                return None
            return await search_vectors(
                query_vector=q_vecs[0],
                top_k=max(top_k * 2, 8),
                customer_id=str(customer_id) if customer_id else None,
                min_score=max(0.15, threshold - 0.12),
            )

        qdrant_hits = await asyncio.wait_for(_semantic_lookup(), timeout=vector_budget)
    except Exception:
        qdrant_hits = None

    bm25_by_doc_chunk: Dict[Tuple[str, int], float] = {}
    for idx, bm_val in bm25_scores.items():
        chunk, doc = rows[idx]
        bm25_by_doc_chunk[(str(doc.id), int(chunk.chunk_index))] = bm_val

    if qdrant_hits is None:
        return rank_chunks_bm25(query, rows, top_k=top_k), "bm25_only"

    merged: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for hit in qdrant_hits:
        key = (str(hit["document_id"]), int(hit["chunk_index"]))
        vec_score = float(hit.get("vector_score") or 0.0)
        bm_raw = bm25_by_doc_chunk.get(key, 0.0)
        bm_norm = (bm_raw / max_bm25) if max_bm25 > 0 else 0.0
        if vec_score < threshold and bm_raw <= 0.0:
            continue
        combined = (0.68 * max(0.0, vec_score)) + (0.32 * bm_norm)
        hit["score"] = round(combined, 4)
        hit["bm25_score"] = round(bm_raw, 4) if bm_raw > 0 else 0.0
        merged[key] = hit

    # Also include strong exact-name/BM25 lexical hits when exact proper noun matched even if vector score missed
    if max_bm25 > 0:
        for idx, bm_raw in bm25_scores.items():
            chunk, doc = rows[idx]
            key = (str(doc.id), int(chunk.chunk_index))
            if key in merged:
                continue
            bm_norm = bm_raw / max_bm25
            if bm_norm < 0.45:
                continue
            merged[key] = {
                "chunk_id": chunk.id,
                "document_id": doc.id,
                "document_name": doc.name,
                "file_type": doc.file_type,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "token_count": chunk.token_count,
                "score": round(0.32 * bm_norm, 4),
                "vector_score": None,
                "bm25_score": round(bm_raw, 4),
                "content": chunk.content,
            }

    ranked = list(merged.values())
    ranked.sort(key=lambda item: item["score"], reverse=True)
    # Remove any duplicates by normalized content snippet
    deduped: List[Dict[str, Any]] = []
    seen_hashes = set()
    for item in ranked:
        chash = compute_content_hash(item.get("content", ""))
        if chash in seen_hashes:
            continue
        seen_hashes.add(chash)
        deduped.append(item)
        if len(deduped) >= top_k:
            break
    return deduped, "qdrant_hybrid"


def lookup_matching_customers(
    db: Session,
    query: str,
    *,
    customer_id: Optional[uuid.UUID] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Perform exact PostgreSQL customer record lookup for customer-specific or entity queries."""
    tokens = [t for t in _tokenize(query) if len(t) >= 3]
    if not tokens and customer_id is None:
        return []

    stmt = select(Customer)
    if customer_id is not None:
        stmt = stmt.where(Customer.id == customer_id)

    if tokens:
        filters = []
        for tok in tokens[:5]:
            pat = f"%{tok}%"
            filters.append(Customer.name.ilike(pat))
            filters.append(Customer.enquiry_category.ilike(pat))
            filters.append(Customer.previous_summary.ilike(pat))
        stmt = stmt.where(or_(*filters))

    rows = list(db.execute(stmt.limit(limit)).scalars().all())
    return [
        {
            "customer_id": str(c.id),
            "name": c.name,
            "customer_type": c.customer_type,
            "preferred_language": c.preferred_language,
            "enquiry_category": c.enquiry_category or "General Enquiry",
            "previous_summary": c.previous_summary or "",
        }
        for c in rows
    ]
