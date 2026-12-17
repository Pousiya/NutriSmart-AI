"""Thread-safe in-memory TTL cache (with optional JSON disk persistence)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class TTLCache:
    """In-memory TTL cache keyed by arbitrary hashable keys."""

    def __init__(self, ttl_seconds: int = 86400, disk_path: Path | None = None) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, Any]] = {}
        self._disk_path = disk_path
        if disk_path is not None and disk_path.exists():
            try:
                raw = json.loads(disk_path.read_text(encoding="utf-8"))
                now = time.time()
                for k, entry in raw.items():
                    if entry.get("expires_at", 0) > now:
                        self._store[k] = (entry["expires_at"], entry["value"])
            except Exception:
                self._store = {}

    @staticmethod
    def _make_key(provider: str, key: str) -> str:
        return f"{provider.lower()}::{key.strip().lower()}"

    def get(self, provider: str, key: str) -> Any | None:
        cache_key = self._make_key(provider, key)
        with self._lock:
            item = self._store.get(cache_key)
            if item is None:
                return None
            expires_at, value = item
            if time.time() > expires_at:
                del self._store[cache_key]
                return None
            return value

    def set(self, provider: str, key: str, value: Any) -> None:
        cache_key = self._make_key(provider, key)
        expires_at = time.time() + self._ttl
        with self._lock:
            self._store[cache_key] = (expires_at, value)
            if self._disk_path is not None:
                try:
                    serializable = {
                        k: {"expires_at": exp, "value": val}
                        for k, (exp, val) in self._store.items()
                    }
                    self._disk_path.parent.mkdir(parents=True, exist_ok=True)
                    self._disk_path.write_text(
                        json.dumps(serializable, default=str), encoding="utf-8"
                    )
                except Exception:
                    pass

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
