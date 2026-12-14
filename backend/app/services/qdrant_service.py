"""Qdrant vector database client, collection schema, indexing, and tenant-filtered search."""

import asyncio
import hashlib
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from qdrant_client import QdrantClient, models
import numpy as np

from app.core.config import settings

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENT: Optional[QdrantClient] = None
_CACHED_MODE: str = "uninitialized"
_VERIFIED_COLLECTIONS: set[tuple[str, str]] = set()
_CACHED_HEALTH: Optional[tuple[float, Dict[str, Any]]] = None
_HEALTH_CACHE_TTL_SECONDS = 10.0
_VECTOR_MIRROR_CACHE: Dict[tuple[str, str], tuple[float, np.ndarray, List[tuple[str, Dict[str, Any]]]]] = {}
_VECTOR_MIRROR_TTL_SECONDS = 300.0
_VECTOR_MIRROR_MAX_POINTS = 500


def _invalidate_vector_mirror() -> None:
    _VECTOR_MIRROR_CACHE.clear()


def build_point_id(document_id: str, chunk_index: int, content_hash: str) -> str:
    """Create deterministic UUIDv5 point ID to prevent duplicate points on re-index/migration."""
    seed = f"{document_id}:{chunk_index}:{content_hash}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def compute_content_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


def _create_qdrant_client() -> tuple[QdrantClient, str]:
    url = (settings.QDRANT_URL or "").strip()
    api_key = (settings.QDRANT_API_KEY or "").strip() or None
    local_path = (settings.QDRANT_LOCAL_PATH or "").strip()

    if url and url.startswith(("http://", "https://")):
        try:
            remote = QdrantClient(
                url=url,
                api_key=api_key,
                timeout=max(1, int(settings.QDRANT_TIMEOUT_SECONDS)),
            )
            colls = remote.get_collections()
            if any(c.name == settings.QDRANT_COLLECTION_NAME for c in getattr(colls, "collections", []) or []):
                _VERIFIED_COLLECTIONS.add(("remote", settings.QDRANT_COLLECTION_NAME))
            return remote, "remote"
        except Exception:
            if settings.APP_ENV != "development" or not local_path:
                raise

    if local_path:
        Path(local_path).mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=local_path), "local_disk"

    return QdrantClient(location=":memory:"), "memory"


def get_qdrant_client() -> tuple[QdrantClient, str]:
    """Return cached Qdrant client and active mode ('remote' | 'local_disk' | 'memory')."""
    global _CACHED_CLIENT, _CACHED_MODE
    if _CACHED_CLIENT is not None:
        return _CACHED_CLIENT, _CACHED_MODE
    with _CLIENT_LOCK:
        if _CACHED_CLIENT is None:
            _CACHED_CLIENT, _CACHED_MODE = _create_qdrant_client()
        return _CACHED_CLIENT, _CACHED_MODE


def reset_qdrant_client_cache() -> None:
    """Reset cached client (used when configuration changes or in isolated tests)."""
    global _CACHED_CLIENT, _CACHED_MODE, _CACHED_HEALTH
    with _CLIENT_LOCK:
        if _CACHED_CLIENT is not None:
            try:
                _CACHED_CLIENT.close()
            except Exception:
                pass
        _CACHED_CLIENT = None
        _CACHED_MODE = "uninitialized"
        _CACHED_HEALTH = None
        _VERIFIED_COLLECTIONS.clear()
        _invalidate_vector_mirror()


def _ensure_collection_sync(vector_size: int) -> str:
    client, mode = get_qdrant_client()
    name = settings.QDRANT_COLLECTION_NAME
    existing = [c.name for c in client.get_collections().collections]

    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
    else:
        info = client.get_collection(name)
        current_dim = getattr(info.config.params.vectors, "size", None)
        if current_dim is not None and int(current_dim) != int(vector_size):
            # Recreate only if empty or mismatched dimensions during model migration
            points_count = int(getattr(info, "points_count", 0) or 0)
            if points_count == 0:
                client.delete_collection(name)
                client.create_collection(
                    collection_name=name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )

    for field_name in ("document_id", "customer_id", "tenant_id", "source_type", "content_hash"):
        try:
            client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass
    _VERIFIED_COLLECTIONS.add((mode, name))
    return mode


async def ensure_collection(vector_size: int) -> str:
    return await asyncio.to_thread(_ensure_collection_sync, vector_size)


def _replace_document_points_sync(document_id: str, points: List[models.PointStruct]) -> int:
    if not points:
        return 0
    vector_size = len(points[0].vector)  # type: ignore[arg-type]
    _ensure_collection_sync(vector_size)
    client, _ = get_qdrant_client()
    name = settings.QDRANT_COLLECTION_NAME

    # Remove old points for this document_id before upserting to prevent stale/duplicate chunks
    client.delete(
        collection_name=name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=str(document_id)),
                    )
                ]
            )
        ),
        wait=True,
    )
    _invalidate_vector_mirror()

    # Deduplicate by point ID inside batch
    unique: Dict[str, models.PointStruct] = {}
    for pt in points:
        unique[str(pt.id)] = pt

    client.upsert(collection_name=name, points=list(unique.values()), wait=True)
    _invalidate_vector_mirror()
    return len(unique)


async def replace_document_points(document_id: str, points: List[models.PointStruct]) -> int:
    return await asyncio.to_thread(_replace_document_points_sync, document_id, points)


def _delete_document_points_sync(document_id: str) -> None:
    client, _ = get_qdrant_client()
    name = settings.QDRANT_COLLECTION_NAME
    existing = [c.name for c in client.get_collections().collections]
    if name not in existing:
        return
    client.delete(
        collection_name=name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=str(document_id)),
                    )
                ]
            )
        ),
        wait=True,
    )
    _invalidate_vector_mirror()


async def delete_document_points(document_id: str) -> None:
    await asyncio.to_thread(_delete_document_points_sync, document_id)


def _count_document_points_sync(document_id: Optional[str] = None) -> int:
    client, _ = get_qdrant_client()
    name = settings.QDRANT_COLLECTION_NAME
    existing = [c.name for c in client.get_collections().collections]
    if name not in existing:
        return 0
    flt = None
    if document_id is not None:
        flt = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=str(document_id)),
                )
            ]
        )
    res = client.count(collection_name=name, count_filter=flt, exact=True)
    return int(getattr(res, "count", 0) or 0)


async def count_document_points(document_id: Optional[str] = None) -> int:
    return await asyncio.to_thread(_count_document_points_sync, document_id)


def _hydrate_vector_mirror_sync() -> bool:
    """Pull compact Qdrant collection (<=500 points) once into RAM so voice RAG avoids repeat HTTPS hops."""
    client, mode = get_qdrant_client()
    name = settings.QDRANT_COLLECTION_NAME
    if (mode, name) not in _VERIFIED_COLLECTIONS:
        existing = [c.name for c in client.get_collections().collections]
        if name not in existing:
            return False
        _VERIFIED_COLLECTIONS.add((mode, name))
    records, _next_off = client.scroll(
        collection_name=name,
        limit=_VECTOR_MIRROR_MAX_POINTS + 1,
        with_payload=True,
        with_vectors=True,
    )
    if not records or len(records) > _VECTOR_MIRROR_MAX_POINTS:
        _VECTOR_MIRROR_CACHE.pop((mode, name), None)
        return False

    vecs: List[List[float]] = []
    meta: List[tuple[str, Dict[str, Any]]] = []
    for rec in records:
        vec = getattr(rec, "vector", None)
        if not vec or not isinstance(vec, list):
            continue
        vecs.append(vec)
        meta.append((str(rec.id), dict(rec.payload or {})))
    if not vecs:
        return False

    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    mat = mat / norms
    _VECTOR_MIRROR_CACHE[(mode, name)] = (time.monotonic(), mat, meta)
    return True


async def warm_qdrant_vector_cache() -> None:
    """Warm Qdrant client and hydrate compact in-RAM vector mirror without blocking event loop."""
    try:
        await asyncio.to_thread(_hydrate_vector_mirror_sync)
    except Exception:
        pass


def _search_vectors_sync(
    *,
    query_vector: List[float],
    top_k: int = 4,
    customer_id: Optional[str] = None,
    document_id: Optional[str] = None,
    min_score: float = 0.35,
) -> List[Dict[str, Any]]:
    client, mode = get_qdrant_client()
    name = settings.QDRANT_COLLECTION_NAME
    if (mode, name) not in _VERIFIED_COLLECTIONS:
        existing = [c.name for c in client.get_collections().collections]
        if name not in existing:
            return []
        _VERIFIED_COLLECTIONS.add((mode, name))

    # Check warm in-RAM mirror of Qdrant vectors (<0.5ms cosine similarity for <=500-chunk KBs)
    mirror = _VECTOR_MIRROR_CACHE.get((mode, name))
    if mirror is not None and (time.monotonic() - mirror[0]) <= _VECTOR_MIRROR_TTL_SECONDS:
        mat, meta = mirror[1], mirror[2]
        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 1e-12 and mat.shape[1] == q_arr.shape[0]:
            scores = mat @ (q_arr / q_norm)
            order = np.argsort(-scores)
            hits: List[Dict[str, Any]] = []
            seen_hashes = set()
            for idx in order:
                sc = float(scores[int(idx)])
                if sc < min_score:
                    break
                pid, payload = meta[int(idx)]
                if document_id and str(payload.get("document_id") or "") != str(document_id):
                    continue
                if customer_id:
                    p_cust = payload.get("customer_id")
                    if p_cust is not None and str(p_cust) != str(customer_id):
                        continue
                chash = payload.get("content_hash") or compute_content_hash(payload.get("content", ""))
                if chash in seen_hashes:
                    continue
                seen_hashes.add(chash)
                hits.append(
                    {
                        "point_id": pid,
                        "chunk_id": payload.get("chunk_id") or pid,
                        "document_id": payload.get("document_id"),
                        "document_name": payload.get("source_filename") or payload.get("document_title") or "Document",
                        "document_title": payload.get("document_title"),
                        "file_type": payload.get("source_type") or "PDF",
                        "chunk_index": int(payload.get("chunk_index", 0)),
                        "page_number": payload.get("page_number"),
                        "token_count": int(payload.get("token_count", 0)),
                        "customer_id": payload.get("customer_id"),
                        "score": round(sc, 4),
                        "vector_score": round(sc, 4),
                        "bm25_score": None,
                        "content": payload.get("content", ""),
                        "content_hash": chash,
                    }
                )
                if len(hits) >= max(1, top_k):
                    break
            return hits

    must_conditions: List[Any] = []
    if document_id:
        must_conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=str(document_id)),
            )
        )
    if customer_id:
        # Customer sees shared company knowledge (customer_id is null) OR their own customer docs
        must_conditions.append(
            models.Filter(
                should=[
                    models.FieldCondition(
                        key="customer_id",
                        match=models.MatchValue(value=str(customer_id)),
                    ),
                    models.IsNullCondition(
                        is_null=models.PayloadField(key="customer_id")
                    ),
                ]
            )
        )

    query_filter = models.Filter(must=must_conditions) if must_conditions else None
    response = client.query_points(
        collection_name=name,
        query=query_vector,
        query_filter=query_filter,
        limit=max(1, top_k),
        score_threshold=min_score,
        with_payload=True,
    )

    hits: List[Dict[str, Any]] = []
    seen_hashes = set()
    for point in getattr(response, "points", []) or []:
        payload = dict(point.payload or {})
        chash = payload.get("content_hash") or compute_content_hash(payload.get("content", ""))
        if chash in seen_hashes:
            continue
        seen_hashes.add(chash)
        hits.append(
            {
                "point_id": str(point.id),
                "chunk_id": payload.get("chunk_id") or str(point.id),
                "document_id": payload.get("document_id"),
                "document_name": payload.get("source_filename") or payload.get("document_title") or "Document",
                "document_title": payload.get("document_title"),
                "file_type": payload.get("source_type") or "PDF",
                "chunk_index": int(payload.get("chunk_index", 0)),
                "page_number": payload.get("page_number"),
                "token_count": int(payload.get("token_count", 0)),
                "customer_id": payload.get("customer_id"),
                "score": round(float(point.score), 4),
                "vector_score": round(float(point.score), 4),
                "bm25_score": None,
                "content": payload.get("content", ""),
                "content_hash": chash,
            }
        )
    return hits


async def search_vectors(
    *,
    query_vector: List[float],
    top_k: int = 4,
    customer_id: Optional[str] = None,
    document_id: Optional[str] = None,
    min_score: float = 0.35,
) -> List[Dict[str, Any]]:
    warm_cap = 2.0 if _CACHED_CLIENT is not None else 3.5
    voice_search_timeout = min(warm_cap, float(settings.QDRANT_TIMEOUT_SECONDS or warm_cap))
    return await asyncio.wait_for(
        asyncio.to_thread(
            _search_vectors_sync,
            query_vector=query_vector,
            top_k=top_k,
            customer_id=customer_id,
            document_id=document_id,
            min_score=min_score,
        ),
        timeout=voice_search_timeout,
    )


def _health_check_sync() -> Dict[str, Any]:
    global _CACHED_HEALTH
    now = time.monotonic()
    if _CACHED_HEALTH is not None:
        cached_at, payload = _CACHED_HEALTH
        if (now - cached_at) <= _HEALTH_CACHE_TTL_SECONDS:
            return dict(payload)
    try:
        client, mode = get_qdrant_client()
        name = settings.QDRANT_COLLECTION_NAME
        collections = [c.name for c in client.get_collections().collections]
        exists = name in collections
        points_count = 0
        vector_dim = None
        if exists:
            info = client.get_collection(name)
            points_count = int(getattr(info, "points_count", 0) or 0)
            vector_dim = getattr(info.config.params.vectors, "size", None)
            _VERIFIED_COLLECTIONS.add((mode, name))
        result = {
            "connected": True,
            "mode": mode,
            "collection_name": name,
            "collection_exists": exists,
            "points_count": points_count,
            "vector_dimension": vector_dim,
            "status": "Connected" if mode == "remote" else f"Local ({mode})",
        }
        _CACHED_HEALTH = (now, dict(result))
        return result
    except Exception as exc:
        _CACHED_HEALTH = None
        return {
            "connected": False,
            "mode": "unavailable",
            "collection_name": settings.QDRANT_COLLECTION_NAME,
            "collection_exists": False,
            "points_count": 0,
            "vector_dimension": None,
            "status": f"Disconnected ({exc.__class__.__name__})",
        }


async def check_qdrant_health() -> Dict[str, Any]:
    return await asyncio.to_thread(_health_check_sync)


async def warmup_qdrant() -> None:
    """Pre-warm Qdrant client, collection metadata, and cached health in a worker thread at startup."""
    try:
        await asyncio.to_thread(_health_check_sync)
    except Exception:
        pass
