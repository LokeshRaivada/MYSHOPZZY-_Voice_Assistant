"""Short-term conversation session memory (Redis when configured, TTL in-memory fallback)."""

import json
import threading
import time
from typing import Dict, List, Optional, Tuple

from app.core.config import settings


_SESSION_MAX_STORED_TURNS = 24


def _compact_snippet(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    cut = clean[: max(1, max_chars - 3)].rsplit(" ", 1)[0].strip()
    return f"{cut or clean[: max_chars - 3]}..."


def compact_history_turns(
    turns: List[Dict[str, str]],
    *,
    recent_turns: int = 3,
    max_summary_chars: int = 420,
    max_msg_chars: int = 240,
) -> List[Dict[str, str]]:
    """Keep recent turns verbatim + fold older turns into a tiny rolling summary for O(1) prompt size."""
    cleaned: List[Dict[str, str]] = [
        {
            "role": "ai" if t.get("role") in {"ai", "assistant", "model"} else "customer",
            "content": " ".join(str(t.get("content") or "").split()),
        }
        for t in (turns or [])
        if str(t.get("content") or "").strip()
    ]
    if not cleaned:
        return []

    keep_count = max(2, int(recent_turns) * 2)
    recent = [
        {"role": t["role"], "content": _compact_snippet(t["content"], max_msg_chars)}
        for t in cleaned[-keep_count:]
    ]
    older = cleaned[:-keep_count]
    if not older:
        return recent

    cust_topics: List[str] = []
    ai_notes: List[str] = []
    for item in older:
        if item["role"] == "customer":
            cust_topics.append(_compact_snippet(item["content"], 68))
        else:
            ai_notes.append(_compact_snippet(item["content"], 68))

    parts: List[str] = []
    if cust_topics:
        parts.append("Caller asked: " + "; ".join(cust_topics[-4:]))
    if ai_notes:
        parts.append("Covered: " + "; ".join(ai_notes[-3:]))
    summary_text = _compact_snippet(" | ".join(parts), max_summary_chars)
    if not summary_text:
        return recent

    return [
        {
            "role": "customer",
            "content": f"[Earlier call context ({len(older) // 2 or 1} prior turns): {summary_text}]",
        },
        *recent,
    ]


class SessionMemoryService:
    """Manages per-conversation turn history with TTL expiration."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}
        self._redis_client = None
        self._backend = "in_memory"

        if settings.REDIS_URL:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(
                    settings.REDIS_URL, decode_responses=True, socket_connect_timeout=1
                )
                client.ping()
                self._redis_client = client
                self._backend = "redis"
            except Exception:
                self._redis_client = None
                self._backend = "in_memory"

    @property
    def backend_name(self) -> str:
        return self._backend

    def _key(self, conversation_id: str) -> str:
        return f"heits:session:{conversation_id}"

    def _get_raw_turns(self, conversation_id: str) -> List[Dict[str, str]]:
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(self._key(conversation_id))
                if not raw:
                    return []
                return list(json.loads(raw))
            except Exception:
                pass

        with self._lock:
            entry = self._store.get(conversation_id)
            if not entry:
                return []
            expires_at, turns = entry
            if time.time() > expires_at:
                del self._store[conversation_id]
                return []
            return list(turns)

    def get_history(self, conversation_id: str, max_turns: int = 10) -> List[Dict[str, str]]:
        turns = self._get_raw_turns(conversation_id)
        return list(turns[-(max_turns * 2) :])

    def get_compact_history(
        self,
        conversation_id: str,
        *,
        recent_turns: int = 3,
        max_summary_chars: int = 420,
    ) -> List[Dict[str, str]]:
        turns = self._get_raw_turns(conversation_id)
        return compact_history_turns(
            turns,
            recent_turns=recent_turns,
            max_summary_chars=max_summary_chars,
        )

    def append_turn(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str,
        ttl_minutes: int = 30,
        max_turns: int = 10,
    ) -> None:
        ttl_seconds = max(60, ttl_minutes * 60)
        cap = max(max_turns * 2, _SESSION_MAX_STORED_TURNS * 2)

        if self._redis_client is not None:
            try:
                history = self._get_raw_turns(conversation_id)
                history.append({"role": role, "content": content})
                history = history[-cap:]
                self._redis_client.setex(
                    self._key(conversation_id), ttl_seconds, json.dumps(history)
                )
                return
            except Exception:
                pass

        with self._lock:
            existing = self._store.get(conversation_id)
            turns = list(existing[1]) if existing and time.time() <= existing[0] else []
            turns.append({"role": role, "content": content})
            turns = turns[-cap:]
            self._store[conversation_id] = (time.time() + ttl_seconds, turns)

    def replace_last_ai_turn(
        self,
        conversation_id: str,
        new_content: Optional[str],
        *,
        ttl_minutes: int = 30,
    ) -> bool:
        """Update (or remove if empty) the most recent AI turn when playback is interrupted mid-reply."""
        ttl_seconds = max(60, ttl_minutes * 60)
        changed = False

        def _rewrite(turns: List[Dict[str, str]]) -> List[Dict[str, str]]:
            nonlocal changed
            out = list(turns)
            for idx in range(len(out) - 1, -1, -1):
                role_val = str(out[idx].get("role") or "")
                if role_val in ("ai", "assistant"):
                    changed = True
                    if new_content and new_content.strip():
                        out[idx] = {"role": role_val, "content": new_content.strip()}
                    else:
                        out.pop(idx)
                    break
            return out

        if self._redis_client is not None:
            try:
                history = self._get_raw_turns(conversation_id)
                updated = _rewrite(history)
                self._redis_client.setex(
                    self._key(conversation_id), ttl_seconds, json.dumps(updated)
                )
                return changed
            except Exception:
                pass

        with self._lock:
            existing = self._store.get(conversation_id)
            turns = list(existing[1]) if existing and time.time() <= existing[0] else []
            updated = _rewrite(turns)
            self._store[conversation_id] = (time.time() + ttl_seconds, updated)
            return changed

    def clear(self, conversation_id: str) -> None:
        if self._redis_client is not None:
            try:
                self._redis_client.delete(self._key(conversation_id))
            except Exception:
                pass
        with self._lock:
            self._store.pop(conversation_id, None)


session_memory = SessionMemoryService()
