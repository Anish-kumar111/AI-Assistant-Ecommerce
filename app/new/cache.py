"""Semantic cache: reuse an answer when a new question means the same as a cached one.

Lookup = one matrix multiply of the query embedding against all cached query
embeddings (unit vectors, so dot product = cosine). A hit needs similarity >=
CACHE_THRESHOLD and an entry younger than CACHE_TTL_SECONDS. When full, the least
recently used entry is evicted. ``clear()`` is called whenever the policy documents
change, so stale answers are never served after an edit.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from . import config


class SemanticCache:
    def __init__(self, threshold: float | None = None, ttl: int | None = None,
                 max_size: int | None = None, clock=time.time):
        self.threshold = threshold if threshold is not None else config.CACHE_THRESHOLD
        self.ttl = ttl if ttl is not None else config.CACHE_TTL_SECONDS
        self.max_size = max_size if max_size is not None else config.CACHE_MAX_SIZE
        self.clock = clock
        self._vecs: list[np.ndarray] = []
        self._entries: list[dict] = []       # {"answer", "sources", "created", "last_used"}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def _purge_expired(self, now: float) -> None:
        keep = [i for i, e in enumerate(self._entries) if now - e["created"] < self.ttl]
        if len(keep) != len(self._entries):
            self._vecs = [self._vecs[i] for i in keep]
            self._entries = [self._entries[i] for i in keep]

    def get(self, qvec: np.ndarray) -> dict | None:
        with self._lock:
            now = self.clock()
            self._purge_expired(now)
            if not self._entries:
                self.misses += 1
                return None
            sims = np.stack(self._vecs) @ qvec
            best = int(np.argmax(sims))
            if sims[best] < self.threshold:
                self.misses += 1
                return None
            entry = self._entries[best]
            entry["last_used"] = now
            self.hits += 1
            return {"answer": entry["answer"], "sources": entry["sources"],
                    "similarity": float(sims[best])}

    def put(self, qvec: np.ndarray, answer: str, sources: list[str]) -> None:
        with self._lock:
            now = self.clock()
            self._purge_expired(now)
            if len(self._entries) >= self.max_size:
                lru = min(range(len(self._entries)), key=lambda i: self._entries[i]["last_used"])
                del self._vecs[lru]
                del self._entries[lru]
            self._vecs.append(qvec.astype(np.float32))
            self._entries.append({"answer": answer, "sources": sources,
                                  "created": now, "last_used": now})

    def clear(self) -> None:
        with self._lock:
            self._vecs.clear()
            self._entries.clear()

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"size": len(self._entries), "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0}
