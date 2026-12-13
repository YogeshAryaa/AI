"""Online session memory: Redis when reachable, thread-safe in-memory fallback otherwise."""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Optional

from app.memory.memory_models import SessionState, now_iso

log = logging.getLogger("nlpnlg.memory")


class InMemoryStore:
    name = "memory"

    def __init__(self, max_sessions: int = 5000):
        self._d: "OrderedDict[str, tuple[float, str]]" = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions = max_sessions

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            item = self._d.get(key)
            if not item:
                return None
            if item[0] < time.time():
                self._d.pop(key, None)
                return None
            return item[1]

    def set(self, key: str, value: str, ttl: int) -> None:
        with self._lock:
            self._d[key] = (time.time() + ttl, value)
            self._d.move_to_end(key)
            while len(self._d) > self.max_sessions:
                self._d.popitem(last=False)

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._d.pop(key, None) is not None

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        pass


def build_store(redis_url: str):
    if redis_url:
        try:
            from app.memory.redis_store import RedisStore
            store = RedisStore(redis_url)
            log.info("session store: redis")
            return store
        except Exception as exc:
            log.warning("Redis unavailable (%s); using in-memory session store", type(exc).__name__)
    return InMemoryStore()


class SessionManager:
    def __init__(self, store, ttl: int = 3600, max_turns: int = 10, max_entities: int = 20):
        self.store, self.ttl, self.max_turns, self.max_entities = store, ttl, max_turns, max_entities

    @staticmethod
    def key(tenant_id: Optional[str], session_id: str) -> str:
        return f"{tenant_id or 'default'}::{session_id}"  # tenant + session => no cross-session leakage

    def get(self, tenant_id: Optional[str], session_id: str) -> Optional[SessionState]:
        raw = self.store.get(self.key(tenant_id, session_id))
        return SessionState.model_validate_json(raw) if raw else None

    def get_or_create(self, tenant_id: Optional[str], session_id: str) -> SessionState:
        return self.get(tenant_id, session_id) or SessionState(session_id=session_id, tenant_id=tenant_id or "default")

    def save(self, state: SessionState) -> None:
        state.updated_at = now_iso()
        state.recent_turns = state.recent_turns[-self.max_turns * 2:]
        state.resolved_entities = state.resolved_entities[: self.max_entities]
        self.store.set(self.key(state.tenant_id, state.session_id), state.model_dump_json(), self.ttl)

    def delete(self, tenant_id: Optional[str], session_id: str) -> bool:
        return self.store.delete(self.key(tenant_id, session_id))

    def ping(self) -> bool:
        return self.store.ping()
