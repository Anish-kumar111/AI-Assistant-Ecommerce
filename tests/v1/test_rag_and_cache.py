from __future__ import annotations

import numpy as np

from app.new.cache import SemanticCache
from app.new.rag import VectorStore, chunk_text

from .conftest import REFUND_MD, fake_embed, fake_embed_many


# ── chunking ───────────────────────────────────────────────────
def test_chunk_packs_paragraphs_up_to_size():
    text = "\n\n".join(["a" * 300, "b" * 300, "c" * 300])
    chunks = chunk_text(text, size=700, overlap=0)
    assert chunks == ["a" * 300 + "\n\n" + "b" * 300, "c" * 300]


def test_chunk_carries_overlap_tail_forward():
    p1 = " ".join(["alpha"] * 60)        # ~360 chars
    p2 = " ".join(["omega"] * 60)
    chunks = chunk_text(f"{p1}\n\n{p2}", size=500, overlap=50)
    assert len(chunks) == 2
    assert chunks[1].startswith("alpha")   # tail of chunk 1 carried into chunk 2
    assert chunks[1].endswith("omega")


def test_chunk_splits_oversized_paragraph_on_sentences():
    para = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_text(para, size=200, overlap=0)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)


# ── cosine search ──────────────────────────────────────────────
def test_dot_product_of_unit_vectors_equals_cosine():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=64), rng.normal(size=64)
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    an, bn = a / np.linalg.norm(a), b / np.linalg.norm(b)
    assert np.isclose(an @ bn, cos)


def test_search_ranks_by_cosine(tmp_settings):
    store = VectorStore(embed_fn=fake_embed_many)
    store.sync()
    hits = store.search(fake_embed("how many business days for UPI refunds"), k=2)
    assert hits[0]["section"] == "1. Refund timelines"
    assert hits[0]["score"] >= hits[1]["score"]


# ── incremental sync (change a doc -> only it is re-embedded) ───
def test_sync_reindexes_only_changed_files(tmp_settings):
    docs = tmp_settings / "docs"
    (docs / "gst.md").write_text("# GST\n\n## 1. TCS\n\nTCS is 0.5 percent.", encoding="utf-8")
    calls = []

    def counting_embed(texts):
        calls.append(len(texts))
        return fake_embed_many(texts)

    store = VectorStore(embed_fn=counting_embed)
    first = store.sync()
    assert set(first["added"]) == {"refund_policy.md", "gst.md"}
    n_total = sum(calls)

    assert store.sync()["changed"] is False          # nothing changed -> no embedding calls
    assert sum(calls) == n_total

    (docs / "refund_policy.md").write_text(REFUND_MD.format(upi="2 to 4"), encoding="utf-8")
    calls.clear()
    report = store.sync()
    assert report["updated"] == ["refund_policy.md"]
    gst_chunks = [c for c in store.chunks if c["source"] == "gst.md"]
    assert sum(calls) == len(store.chunks) - len(gst_chunks)   # gst.md not re-embedded
    assert any("2 to 4" in c["text"] for c in store.chunks)
    assert len(store.vectors) == len(store.chunks)

    (docs / "gst.md").unlink()
    assert store.sync()["removed"] == ["gst.md"]
    assert all(c["source"] != "gst.md" for c in store.chunks)


def test_index_persists_and_reloads(tmp_settings):
    store = VectorStore(embed_fn=fake_embed_many)
    store.sync()
    fresh = VectorStore(embed_fn=fake_embed_many)
    assert fresh.load()
    assert fresh.chunks == store.chunks
    assert fresh.sync()["changed"] is False


# ── semantic cache ─────────────────────────────────────────────
def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_cache_hit_above_threshold_and_miss_below():
    cache = SemanticCache(threshold=0.9, ttl=100, max_size=10)
    cache.put(_unit([1, 0, 0]), "answer", ["doc"])
    assert cache.get(_unit([1, 0.1, 0]))["answer"] == "answer"     # cos ~0.995
    assert cache.get(_unit([1, 1, 0])) is None                      # cos ~0.707
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 1


def test_cache_ttl_expiry():
    now = [0.0]
    cache = SemanticCache(threshold=0.9, ttl=10, max_size=10, clock=lambda: now[0])
    cache.put(_unit([1, 0]), "a", [])
    now[0] = 9
    assert cache.get(_unit([1, 0])) is not None
    now[0] = 11
    assert cache.get(_unit([1, 0])) is None
    assert len(cache) == 0


def test_cache_evicts_least_recently_used():
    now = [0.0]
    cache = SemanticCache(threshold=0.99, ttl=1000, max_size=2, clock=lambda: now[0])
    cache.put(_unit([1, 0, 0]), "x", [])
    now[0] = 1
    cache.put(_unit([0, 1, 0]), "y", [])
    now[0] = 2
    cache.get(_unit([1, 0, 0]))                 # touch x -> y is now LRU
    now[0] = 3
    cache.put(_unit([0, 0, 1]), "z", [])
    assert cache.get(_unit([0, 1, 0])) is None
    assert cache.get(_unit([1, 0, 0]))["answer"] == "x"
    assert cache.get(_unit([0, 0, 1]))["answer"] == "z"
