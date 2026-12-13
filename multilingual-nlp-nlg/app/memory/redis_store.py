from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger("nlpnlg.memory")


class RedisStore:
    name = "redis"

    def __init__(self, url: str):
        import redis  # imported lazily so the service runs without Redis installed
        self._r = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2, decode_responses=True)
        self._r.ping()

    def get(self, key: str) -> Optional[str]:
        return self._r.get(f"nlpnlg:{key}")

    def set(self, key: str, value: str, ttl: int) -> None:
        self._r.set(f"nlpnlg:{key}", value, ex=ttl)

    def delete(self, key: str) -> bool:
        return bool(self._r.delete(f"nlpnlg:{key}"))

    def ping(self) -> bool:
        try:
            return bool(self._r.ping())
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._r.close()
        except Exception:
            pass
