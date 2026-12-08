"""Short-term conversation session memory (Redis when configured, TTL in-memory fallback)."""

import json
import threading
import time
from typing import Dict, List, Tuple

from app.core.config import settings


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

    def get_history(self, conversation_id: str, max_turns: int = 10) -> List[Dict[str, str]]:
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(self._key(conversation_id))
                if not raw:
                    return []
                turns = json.loads(raw)
                return turns[-(max_turns * 2) :]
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
            return list(turns[-(max_turns * 2) :])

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

        if self._redis_client is not None:
            try:
                history = self.get_history(conversation_id, max_turns=max_turns)
                history.append({"role": role, "content": content})
                history = history[-(max_turns * 2) :]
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
            turns = turns[-(max_turns * 2) :]
            self._store[conversation_id] = (time.time() + ttl_seconds, turns)

    def clear(self, conversation_id: str) -> None:
        if self._redis_client is not None:
            try:
                self._redis_client.delete(self._key(conversation_id))
            except Exception:
                pass
        with self._lock:
            self._store.pop(conversation_id, None)


session_memory = SessionMemoryService()
