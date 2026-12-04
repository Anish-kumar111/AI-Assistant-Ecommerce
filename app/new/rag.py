"""Minimal RAG: chunk -> embed -> numpy cosine search. No vector DB needed for v1.

Key ideas
---------
* Embeddings are L2-normalised, so for unit vectors a·b = |a||b|cos(theta) = cos(theta).
  One matrix multiply ``vectors @ query`` therefore scores every chunk at once.
* Incremental sync: each file's SHA-256 is stored in a manifest. On sync only new or
  changed files are re-chunked / re-embedded, removed files are dropped. Edit a
  policy PDF and the assistant's answers change on the next sync (watcher or
  POST /kb/reload) - no restart, no full re-index.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

import numpy as np

from . import config
from .loaders import SUPPORTED, load_document

# ── Embeddings ─────────────────────────────────────────────────
_local_model = None
_local_lock = threading.Lock()


def embed_model_id() -> str:
    if config.EMBED_PROVIDER == "openrouter":
        return f"openrouter:{config.OPENROUTER_EMBED_MODEL}"
    return f"local:{config.LOCAL_EMBED_MODEL}"


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.clip(norms, 1e-12, None)).astype(np.float32)


def embed_many(texts: list[str]) -> np.ndarray:
    """Return an (n, dim) float32 matrix of unit vectors."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    texts = [t[:8000] for t in texts]
    if config.EMBED_PROVIDER == "openrouter":
        from .llm import get_client

        out = []
        for i in range(0, len(texts), 64):
            resp = get_client().embeddings.create(model=config.OPENROUTER_EMBED_MODEL,
                                                  input=texts[i:i + 64])
            out.extend(d.embedding for d in resp.data)
        return _normalize(np.asarray(out, dtype=np.float32))

    global _local_model
    with _local_lock:
        if _local_model is None:
            from sentence_transformers import SentenceTransformer

            _local_model = SentenceTransformer(config.LOCAL_EMBED_MODEL,
                                               cache_folder=config.EMBEDDING_CACHE_DIR)
        vecs = _local_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return _normalize(np.asarray(vecs, dtype=np.float32))


def embed(text: str) -> np.ndarray:
    return embed_many([text])[0]


# ── Chunking ───────────────────────────────────────────────────
def _split_long(p: str, size: int) -> list[str]:
    """Split one oversized paragraph on sentence boundaries."""
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", p):
        if cur and len(cur) + len(s) + 1 > size:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Pack paragraphs up to ``size`` chars; carry the last ``overlap`` chars of the
    previous chunk forward so an idea spanning a boundary is not cut in half."""
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    paragraphs = []
    for p in (p.strip() for p in text.split("\n\n")):
        if p:
            paragraphs.extend(_split_long(p, size) if len(p) > size else [p])

    chunks, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= size:
            current = f"{current}\n\n{p}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current and overlap else ""
            if tail and " " in tail:              # start the tail on a word boundary
                tail = tail[tail.index(" ") + 1:]
            current = f"{tail}\n\n{p}".strip() if tail and len(tail) + len(p) + 2 <= size else p
    if current:
        chunks.append(current)
    return chunks


def chunk_document(path: Path) -> list[dict]:
    doc = load_document(path)
    rows = []
    for sec in doc.sections:
        for c in chunk_text(sec.text):
            rows.append({"text": c, "source": doc.source, "title": doc.title,
                         "section": sec.heading})
    return rows


def _embedding_input(chunk: dict) -> str:
    # Title + section give short chunks the context they need to be retrievable.
    return f"{chunk['title']} - {chunk['section']}\n{chunk['text']}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── Store ──────────────────────────────────────────────────────
class VectorStore:
    def __init__(self, embed_fn=None):
        self.embed_fn = embed_fn or embed_many
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.chunks: list[dict] = []
        self.manifest: dict[str, str] = {}     # file name -> sha256
        self.version = 0                       # bumps whenever content changes
        self._lock = threading.Lock()

    # persistence
    def _paths(self):
        d = config.INDEX_DIR
        return f"{d}/vectors.npy", f"{d}/chunks.json", f"{d}/manifest.json"

    def save(self):
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        vp, cp, mp = self._paths()
        np.save(vp, self.vectors)
        Path(cp).write_text(json.dumps(self.chunks), encoding="utf-8")
        Path(mp).write_text(json.dumps({"embed_model": embed_model_id(),
                                        "files": self.manifest}), encoding="utf-8")

    def load(self) -> bool:
        vp, cp, mp = self._paths()
        if not all(os.path.exists(p) for p in (vp, cp, mp)):
            return False
        meta = json.loads(Path(mp).read_text(encoding="utf-8"))
        if meta.get("embed_model") != embed_model_id():
            return False   # embedding model changed -> vectors incompatible, rebuild
        self.vectors = np.load(vp)
        self.chunks = json.loads(Path(cp).read_text(encoding="utf-8"))
        self.manifest = meta.get("files", {})
        self.version += 1
        return True

    def sync(self, directory: str | None = None) -> dict:
        """Re-index only new/changed files; drop removed ones. Thread-safe."""
        directory = directory or config.DOCS_DIR
        files = {p.name: p for p in sorted(Path(directory).glob("**/*"))
                 if p.is_file() and p.suffix.lower() in SUPPORTED}
        hashes = {name: _sha256(p) for name, p in files.items()}
        changed = [n for n, h in hashes.items() if self.manifest.get(n) != h]
        removed = [n for n in self.manifest if n not in hashes]
        report = {"added": [n for n in changed if n not in self.manifest],
                  "updated": [n for n in changed if n in self.manifest],
                  "removed": removed, "changed": bool(changed or removed)}
        if not report["changed"]:
            report["chunks"] = len(self.chunks)
            return report

        new_chunks = [c for n in changed for c in chunk_document(files[n])]
        new_vecs = self.embed_fn([_embedding_input(c) for c in new_chunks]) if new_chunks else None

        with self._lock:
            drop = set(changed) | set(removed)
            keep = [i for i, c in enumerate(self.chunks) if c["source"] not in drop]
            kept_vecs = self.vectors[keep] if keep else None
            parts = [m for m in (kept_vecs, new_vecs) if m is not None and len(m)]
            self.vectors = np.vstack(parts).astype(np.float32) if parts else np.zeros((0, 0), np.float32)
            self.chunks = [self.chunks[i] for i in keep] + new_chunks
            self.manifest = {n: hashes[n] for n in hashes}
            self.version += 1
            self.save()
        report["chunks"] = len(self.chunks)
        return report

    def documents(self) -> list[dict]:
        counts: dict[str, dict] = {}
        for c in self.chunks:
            d = counts.setdefault(c["source"], {"source": c["source"], "title": c["title"],
                                                "chunks": 0})
            d["chunks"] += 1
        return sorted(counts.values(), key=lambda d: d["source"])

    def search(self, query_vec: np.ndarray, k: int | None = None) -> list[dict]:
        k = k or config.TOP_K
        with self._lock:
            vectors, chunks = self.vectors, self.chunks
        if not chunks:
            return []
        scores = vectors @ query_vec            # cosine, since all vectors are unit length
        top = np.argsort(-scores)[:k]
        return [{**chunks[i], "score": float(scores[i])} for i in top]
