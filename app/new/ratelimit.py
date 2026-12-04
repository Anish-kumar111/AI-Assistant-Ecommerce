"""Per-client daily request limit (default 100/day), persisted in SQLite.

Fixed window per UTC day. One atomic UPSERT both checks and increments:

    INSERT ... ON CONFLICT DO UPDATE SET count = count + 1 WHERE count < :limit RETURNING count

If the row is already at the limit, the WHERE fails, nothing is returned and the
request is rejected - no read-then-write race between concurrent requests. Being on
disk, counts survive restarts (an in-memory limiter resets whenever the server reloads).

Client identity: the X-API-Key header (hashed) if sent, otherwise the client IP.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from . import config


@dataclass
class RateInfo:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int

    def headers(self) -> dict[str, str]:
        return {"X-RateLimit-Limit": str(self.limit),
                "X-RateLimit-Remaining": str(self.remaining),
                "X-RateLimit-Reset": str(self.reset_seconds)}


def client_key(api_key: str | None, ip: str | None) -> str:
    if api_key:
        return "key:" + hashlib.sha256(api_key.encode()).hexdigest()[:16]
    return f"ip:{ip or 'unknown'}"


class DailyRateLimiter:
    def __init__(self, path: str | None = None, limit: int | None = None, now=None):
        self.path = path or config.RUNTIME_DB
        self.limit = limit if limit is not None else config.RATE_LIMIT_PER_DAY
        self._now = now or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS rate_limits ("
                           "client TEXT NOT NULL, day TEXT NOT NULL, count INTEGER NOT NULL, "
                           "PRIMARY KEY (client, day))")

    def _window(self) -> tuple[str, int]:
        now = self._now()
        tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return now.date().isoformat(), int((tomorrow - now).total_seconds())

    def hit(self, client: str) -> RateInfo:
        day, reset = self._window()
        with self._lock:
            row = self._conn.execute(
                "INSERT INTO rate_limits (client, day, count) VALUES (?, ?, 1) "
                "ON CONFLICT(client, day) DO UPDATE SET count = count + 1 WHERE count < ? "
                "RETURNING count", (client, day, self.limit)).fetchone()
        if row is None:
            return RateInfo(False, self.limit, 0, reset)
        return RateInfo(True, self.limit, max(self.limit - row[0], 0), reset)

    def peek(self, client: str) -> RateInfo:
        day, reset = self._window()
        row = self._conn.execute("SELECT count FROM rate_limits WHERE client=? AND day=?",
                                 (client, day)).fetchone()
        used = row[0] if row else 0
        return RateInfo(used < self.limit, self.limit, max(self.limit - used, 0), reset)

    def prune(self, keep_days: int = 7) -> None:
        cutoff = (self._now() - timedelta(days=keep_days)).date().isoformat()
        with self._lock:
            self._conn.execute("DELETE FROM rate_limits WHERE day < ?", (cutoff,))
